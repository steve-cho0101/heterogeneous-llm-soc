// mocks.sv
// What the simulation puts in place of Xilinx's clock primitives and AWS's DDR
// controller (sh_ddr, encrypted).

module MMCME4_BASE #(
  parameter real CLKIN1_PERIOD    = 10.0,
  parameter real CLKFBOUT_MULT_F  = 10.0,
  parameter int  DIVCLK_DIVIDE    = 1,
  parameter real CLKOUT0_DIVIDE_F = 20.0,
  parameter int  CLKOUT1_DIVIDE   = 40
)(
  input  logic CLKIN1, CLKFBIN, PWRDWN, RST,
  output logic CLKFBOUT, CLKFBOUTB, CLKOUT0, CLKOUT0B, CLKOUT1, CLKOUT1B, CLKOUT2, CLKOUT2B,
  output logic CLKOUT3, CLKOUT3B, CLKOUT4, CLKOUT5, CLKOUT6, LOCKED
);
  timeunit 1ns; timeprecision 1ps;
  localparam real VCO_NS = CLKIN1_PERIOD * DIVCLK_DIVIDE / CLKFBOUT_MULT_F;

  initial begin
    LOCKED  = 1'b0;
    CLKOUT0 = 1'b0;
    CLKOUT1 = 1'b0;
    #1000 LOCKED = 1'b1;
  end
  always #(VCO_NS * CLKOUT0_DIVIDE_F / 2.0) CLKOUT0 = ~CLKOUT0;
  always #(VCO_NS * CLKOUT1_DIVIDE / 2.0)   CLKOUT1 = ~CLKOUT1;
endmodule

module BUFGMUX (output logic O, input logic I0, I1, S);
  assign O = S ? I1 : I0;
endmodule

// DDR: separate AW and W, random stalls and latency, in order per id. Like the
// real one it has ECC: a partial write to a beat never written stops the
// simulation, and reading one returns an error and noise.
module sh_ddr #(
  parameter bit DDR_PRESENT = 1
)(
  input  logic clk, rst_n, stat_clk, stat_rst_n,
  input  logic CLK_DIMM_DP, CLK_DIMM_DN,
  output logic M_ACT_N, output logic [17:0] M_MA, output logic [1:0] M_BA, M_BG, M_CKE, M_ODT, M_CS_N,
  output logic [1:0] M_CLK_DN, M_CLK_DP, output logic M_PAR,
  inout  wire [63:0] M_DQ, inout wire [7:0] M_ECC, inout wire [17:0] M_DQS_DP, M_DQS_DN,
  output logic cl_RST_DIMM_N,
  input  logic [15:0]  cl_sh_ddr_axi_awid,
  input  logic [63:0]  cl_sh_ddr_axi_awaddr,
  input  logic [7:0]   cl_sh_ddr_axi_awlen,
  input  logic [2:0]   cl_sh_ddr_axi_awsize,
  input  logic         cl_sh_ddr_axi_awvalid,
  input  logic [1:0]   cl_sh_ddr_axi_awburst,
  input  logic         cl_sh_ddr_axi_awuser,
  output logic         cl_sh_ddr_axi_awready,
  input  logic [511:0] cl_sh_ddr_axi_wdata,
  input  logic [63:0]  cl_sh_ddr_axi_wstrb,
  input  logic         cl_sh_ddr_axi_wlast,
  input  logic         cl_sh_ddr_axi_wvalid,
  output logic         cl_sh_ddr_axi_wready,
  output logic [15:0]  cl_sh_ddr_axi_bid,
  output logic [1:0]   cl_sh_ddr_axi_bresp,
  output logic         cl_sh_ddr_axi_bvalid,
  input  logic         cl_sh_ddr_axi_bready,
  input  logic [15:0]  cl_sh_ddr_axi_arid,
  input  logic [63:0]  cl_sh_ddr_axi_araddr,
  input  logic [7:0]   cl_sh_ddr_axi_arlen,
  input  logic [2:0]   cl_sh_ddr_axi_arsize,
  input  logic         cl_sh_ddr_axi_arvalid,
  input  logic [1:0]   cl_sh_ddr_axi_arburst,
  input  logic         cl_sh_ddr_axi_aruser,
  output logic         cl_sh_ddr_axi_arready,
  output logic [15:0]  cl_sh_ddr_axi_rid,
  output logic [511:0] cl_sh_ddr_axi_rdata,
  output logic [1:0]   cl_sh_ddr_axi_rresp,
  output logic         cl_sh_ddr_axi_rlast,
  output logic         cl_sh_ddr_axi_rvalid,
  input  logic         cl_sh_ddr_axi_rready,
  input  logic         sh_ddr_stat_bus_wr, sh_ddr_stat_bus_rd,
  input  logic [7:0]   sh_ddr_stat_bus_addr,
  input  logic [31:0]  sh_ddr_stat_bus_wdata,
  output logic         sh_ddr_stat_bus_ack,
  output logic [7:0]   ddr_sh_stat_int,
  output logic [31:0]  sh_ddr_stat_bus_rdata,
  output logic         sh_cl_ddr_is_ready
);

  localparam int QUEUE = 64;
  int latency = 45, jitter = 20, stall = 10;    // clk cycles; stall: percent of cycles without ready

  logic [511:0] mem [logic [63:0]];             // by beat; an entry exists once written

  typedef struct {
    logic [15:0]  id;
    logic [63:0]  line;
    longint       due;
  } req_t;
  typedef struct {
    logic [511:0] data;
    logic [63:0]  strb;
  } dat_t;

  req_t   rq [$], aq [$], wq [$];
  dat_t   dq [$], wd [$];
  longint now = 0, last_r [logic [15:0]], last_b [logic [15:0]];
  int     noise_reads = 0;

  initial begin
    void'($value$plusargs("DDR_LATENCY=%d", latency));
    void'($value$plusargs("DDR_JITTER=%d", jitter));
    void'($value$plusargs("DDR_STALL=%d", stall));
  end

  function automatic longint due(logic [15:0] id, ref longint last [logic [15:0]]);
    longint t = now + longint'(latency) + longint'($urandom_range(jitter, 0));
    if (last.exists(id) && last[id] > t) t = last[id];
    last[id] = t;
    return t;
  endfunction

  function automatic void write(req_t a, dat_t d);
    logic [511:0] m;
    if (!mem.exists(a.line)) begin
      if (d.strb != '1) $fatal(1, "sh_ddr: partial write to %h, never written before (ECC)", {a.line[57:0], 6'b0});
      mem[a.line] = '0;
    end
    for (int k = 0; k < 64; k++) m[8*k +: 8] = {8{d.strb[k]}};
    mem[a.line] = (mem[a.line] & ~m) | (d.data & m);
  endfunction

  assign cl_sh_ddr_axi_rlast = 1'b1;
  assign {M_ACT_N, M_MA, M_BA, M_BG, M_CKE, M_ODT, M_CS_N, M_CLK_DN, M_CLK_DP, M_PAR, cl_RST_DIMM_N} = '0;
  assign ddr_sh_stat_int = '0;

  always @(posedge stat_clk) begin
    sh_ddr_stat_bus_ack   <= stat_rst_n && (sh_ddr_stat_bus_wr || sh_ddr_stat_bus_rd);
    sh_ddr_stat_bus_rdata <= {24'hABCDEF, sh_ddr_stat_bus_addr};
  end

  always @(posedge clk) begin
    now <= now + 1;
    sh_cl_ddr_is_ready <= rst_n && now > 500;           // calibration
    if (!rst_n) begin
      cl_sh_ddr_axi_awready <= 1'b0;
      cl_sh_ddr_axi_wready  <= 1'b0;
      cl_sh_ddr_axi_arready <= 1'b0;
      cl_sh_ddr_axi_bvalid  <= 1'b0;
      cl_sh_ddr_axi_rvalid  <= 1'b0;
    end else begin
      if (cl_sh_ddr_axi_awvalid || cl_sh_ddr_axi_wvalid || cl_sh_ddr_axi_arvalid)
        if (!sh_cl_ddr_is_ready) $fatal(1, "sh_ddr: a request before calibration ended");
      if (cl_sh_ddr_axi_awvalid && cl_sh_ddr_axi_awready) begin
        if (cl_sh_ddr_axi_awlen != 0 || cl_sh_ddr_axi_awsize != 6) $fatal(1, "sh_ddr: single 64-byte beats only");
        aq.push_back('{id: cl_sh_ddr_axi_awid, line: cl_sh_ddr_axi_awaddr >> 6, due: due(cl_sh_ddr_axi_awid, last_b)});
      end
      if (cl_sh_ddr_axi_wvalid && cl_sh_ddr_axi_wready)
        dq.push_back('{data: cl_sh_ddr_axi_wdata, strb: cl_sh_ddr_axi_wstrb});
      if (aq.size() != 0 && dq.size() != 0) begin       // the n-th data belongs to the n-th address
        wq.push_back(aq.pop_front());
        wd.push_back(dq.pop_front());
      end
      if (cl_sh_ddr_axi_arvalid && cl_sh_ddr_axi_arready) begin
        if (cl_sh_ddr_axi_arlen != 0 || cl_sh_ddr_axi_arsize != 6) $fatal(1, "sh_ddr: single 64-byte beats only");
        rq.push_back('{id: cl_sh_ddr_axi_arid, line: cl_sh_ddr_axi_araddr >> 6, due: due(cl_sh_ddr_axi_arid, last_r)});
      end

      // Answers; a write takes effect, and a read takes its data, when answered
      if (!cl_sh_ddr_axi_bvalid || cl_sh_ddr_axi_bready) begin
        cl_sh_ddr_axi_bvalid <= 1'b0;
        foreach (wq[i])
          if (wq[i].due <= now) begin
            write(wq[i], wd[i]);
            cl_sh_ddr_axi_bvalid <= 1'b1;
            cl_sh_ddr_axi_bid    <= wq[i].id;
            cl_sh_ddr_axi_bresp  <= 2'b00;
            wq.delete(i);
            wd.delete(i);
            break;
          end
      end
      if (!cl_sh_ddr_axi_rvalid || cl_sh_ddr_axi_rready) begin
        cl_sh_ddr_axi_rvalid <= 1'b0;
        foreach (rq[i])
          if (rq[i].due <= now) begin
            cl_sh_ddr_axi_rvalid <= 1'b1;
            cl_sh_ddr_axi_rid    <= rq[i].id;
            if (mem.exists(rq[i].line)) begin
              cl_sh_ddr_axi_rdata <= mem[rq[i].line];
              cl_sh_ddr_axi_rresp <= 2'b00;
            end else begin
              cl_sh_ddr_axi_rdata <= {16{$urandom}};
              cl_sh_ddr_axi_rresp <= 2'b10;
              noise_reads <= noise_reads + 1;
            end
            rq.delete(i);
            break;
          end
      end

      cl_sh_ddr_axi_awready <= aq.size() < QUEUE && wq.size() < QUEUE && $urandom_range(99, 0) >= stall;
      cl_sh_ddr_axi_wready  <= dq.size() < QUEUE && $urandom_range(99, 0) >= stall;
      cl_sh_ddr_axi_arready <= rq.size() < QUEUE && $urandom_range(99, 0) >= stall;
    end
  end

endmodule
