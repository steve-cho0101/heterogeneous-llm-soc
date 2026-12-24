// f2_soc.sv
// soc_top on the FPGA, without anything AWS-specific (cl_soc.sv has that).
//
//   clk_main (250 MHz)                       | clk_soc
//   PCIS --> f2_mem --> DDR                  |
//              ^-- async FIFOs --------------|-- soc_top AXI
//   OCL  --> f2_regs                         |
//              ^-- async FIFO (events) ------|-- console, marks
//
// The host holds the SoC in reset (CTRL.run = 0), writes program and image
// into DDR over PCIS, sets run, and reads events until the program halts.

module f2_soc
  import soc_pkg::*;
  import f2_pkg::*;
#(
  parameter int PRED      = core_pkg::PRED_BIMODAL,
  parameter int EV_DEPTH  = 1024,
  parameter int DDR_PIPE  = 3,          // register stages to and from DDR and the shell
  parameter int HOST_PIPE = 2
)(
  input  logic          clk_main,
  input  logic          rst_main,       // synchronous to clk_main
  input  logic          clk_soc,
  input  logic          locked,
  output logic          slow,
  input  logic          ddr_ready,

  // PCIS (host memory accesses)
  input  logic          h_awvalid,
  output logic          h_awready,
  input  logic [15:0]   h_awid,
  input  logic [63:0]   h_awaddr,
  input  logic          h_wvalid,
  output logic          h_wready,
  input  logic [511:0]  h_wdata,
  input  logic [63:0]   h_wstrb,
  input  logic          h_wlast,
  output logic          h_bvalid,
  input  logic          h_bready,
  output logic [15:0]   h_bid,
  output logic [1:0]    h_bresp,
  input  logic          h_arvalid,
  output logic          h_arready,
  input  logic [15:0]   h_arid,
  input  logic [63:0]   h_araddr,
  input  logic [7:0]    h_arlen,
  output logic          h_rvalid,
  input  logic          h_rready,
  output logic [15:0]   h_rid,
  output logic [511:0]  h_rdata,
  output logic [1:0]    h_rresp,
  output logic          h_rlast,

  // OCL (host registers)
  input  logic          o_awvalid,
  output logic          o_awready,
  input  logic [31:0]   o_awaddr,
  input  logic          o_wvalid,
  output logic          o_wready,
  input  logic [31:0]   o_wdata,
  output logic          o_bvalid,
  input  logic          o_bready,
  input  logic          o_arvalid,
  output logic          o_arready,
  input  logic [31:0]   o_araddr,
  output logic          o_rvalid,
  input  logic          o_rready,
  output logic [31:0]   o_rdata,

  // DDR: single 64-byte beats
  output logic          d_awvalid,
  input  logic          d_awready,
  output logic [63:0]   d_awaddr,
  output logic [15:0]   d_awid,
  output logic          d_wvalid,
  input  logic          d_wready,
  output logic [511:0]  d_wdata,
  output logic [63:0]   d_wstrb,
  input  logic          d_bvalid,
  output logic          d_bready,
  input  logic [15:0]   d_bid,
  input  logic [1:0]    d_bresp,
  output logic          d_arvalid,
  input  logic          d_arready,
  output logic [63:0]   d_araddr,
  output logic [15:0]   d_arid,
  input  logic          d_rvalid,
  output logic          d_rready,
  input  logic [15:0]   d_rid,
  input  logic [1:0]    d_rresp,
  input  logic [511:0]  d_rdata
);

  // --------------------------------------------------------------------------
  // Resets: run = 0 resets the SoC and both sides of every FIFO
  // --------------------------------------------------------------------------
  logic run, link_rst;
  (* ASYNC_REG = "TRUE" *) logic run_s1, run_s2;
  logic rst_soc;

  always_ff @(posedge clk_main) link_rst <= rst_main || !run;

  always_ff @(posedge clk_soc) begin
    run_s1  <= !link_rst;
    run_s2  <= run_s1;
    rst_soc <= !run_s2;
  end

  // --------------------------------------------------------------------------
  // SoC
  // --------------------------------------------------------------------------
  axi_req_t    axi_req;
  axi_resp_t   axi_resp;
  logic        halt, console_valid, mark_valid;
  logic [31:0] exit_code, mark_value;
  logic [7:0]  console_byte;

  soc_top #(.PRED(PRED)) u_soc (
    .clk           (clk_soc),
    .rst           (rst_soc),
    .m_axi_req     (axi_req),
    .m_axi_resp    (axi_resp),
    .halt          (halt),
    .exit_code     (exit_code),
    .trace         (),
    .ic_stats      (),
    .dc_stats      (),
    .console_valid (console_valid),
    .console_byte  (console_byte),
    .mark_valid    (mark_valid),
    .mark_value    (mark_value)
  );

  // --------------------------------------------------------------------------
  // Memory traffic, clk_soc <-> clk_main. Beats are whole and aligned on this
  // side: byte strobes say what a narrow write changes.
  // --------------------------------------------------------------------------
  wr_t  sw_in, sw;
  rd_t  sr_in, sr;
  ack_t sb, sb_out;
  rsp_t sd, sd_out;
  logic sw_ready, sr_ready;
  logic sw_v, sw_r, sr_v, sr_r, sb_v, sb_r, sd_v, sd_r;

  assign sw_in = '{line: (ADDR_W-6)'(axi_req.aw.addr[31:6]), id: 16'(axi_req.aw.id),
                   data: axi_req.w.data, strb: axi_req.w.strb};
  assign sr_in = '{line: (ADDR_W-6)'(axi_req.ar.addr[31:6]), id: 16'(axi_req.ar.id)};

  async_fifo #(.W($bits(wr_t)), .DEPTH(16)) u_wr (
    .wr_clk(clk_soc),  .wr_rst(rst_soc),  .wr_valid(axi_req.aw.valid && axi_req.w.valid), .wr_ready(sw_ready), .wr_data(sw_in),
    .rd_clk(clk_main), .rd_rst(link_rst), .rd_valid(sw_v), .rd_ready(sw_r), .rd_data(sw));

  async_fifo #(.W($bits(rd_t)), .DEPTH(16)) u_rd (
    .wr_clk(clk_soc),  .wr_rst(rst_soc),  .wr_valid(axi_req.ar.valid), .wr_ready(sr_ready), .wr_data(sr_in),
    .rd_clk(clk_main), .rd_rst(link_rst), .rd_valid(sr_v), .rd_ready(sr_r), .rd_data(sr));

  logic b_valid, r_valid;

  async_fifo #(.W($bits(ack_t)), .DEPTH(16)) u_ack (
    .wr_clk(clk_main), .wr_rst(link_rst), .wr_valid(sb_v), .wr_ready(sb_r), .wr_data(sb),
    .rd_clk(clk_soc),  .rd_rst(rst_soc),  .rd_valid(b_valid), .rd_ready(axi_req.b_ready), .rd_data(sb_out));

  async_fifo #(.W($bits(rsp_t)), .DEPTH(32)) u_rsp (
    .wr_clk(clk_main), .wr_rst(link_rst), .wr_valid(sd_v), .wr_ready(sd_r), .wr_data(sd),
    .rd_clk(clk_soc),  .rd_rst(rst_soc),  .rd_valid(r_valid), .rd_ready(axi_req.r_ready), .rd_data(sd_out));

  always_comb begin
    axi_resp          = '0;
    axi_resp.aw_ready = sw_ready;
    axi_resp.w_ready  = sw_ready;
    axi_resp.ar_ready = sr_ready;
    axi_resp.b        = '{valid: b_valid, id: axi_id_t'(sb_out.id), resp: sb_out.resp};
    axi_resp.r        = '{valid: r_valid, id: axi_id_t'(sd_out.id), data: sd_out.data, resp: sd_out.resp, last: 1'b1};
  end

  // --------------------------------------------------------------------------
  // Host and DDR, with register stages: the shell, this logic and the DDR
  // controller sit on different dies of the FPGA
  // --------------------------------------------------------------------------
  logic         aw_v, aw_r, w_v, w_r, b_v, b_r, ar_v, ar_r, r_v, r_r, r_last, w_last;
  logic [15:0]  aw_id, b_id, ar_id, r_id;
  logic [63:0]  aw_addr, ar_addr, w_strb;
  logic [511:0] w_data, r_data;
  logic [7:0]   ar_len;
  logic [1:0]   b_resp, r_resp;

  skid #(.W(80), .STAGES(HOST_PIPE)) u_haw (.clk(clk_main), .rst(rst_main),
    .in_valid(h_awvalid), .in_ready(h_awready), .in_data({h_awid, h_awaddr}),
    .out_valid(aw_v), .out_ready(aw_r), .out_data({aw_id, aw_addr}));
  skid #(.W(577), .STAGES(HOST_PIPE)) u_hw (.clk(clk_main), .rst(rst_main),
    .in_valid(h_wvalid), .in_ready(h_wready), .in_data({h_wlast, h_wstrb, h_wdata}),
    .out_valid(w_v), .out_ready(w_r), .out_data({w_last, w_strb, w_data}));
  skid #(.W(18), .STAGES(HOST_PIPE)) u_hb (.clk(clk_main), .rst(rst_main),
    .in_valid(b_v), .in_ready(b_r), .in_data({b_id, b_resp}),
    .out_valid(h_bvalid), .out_ready(h_bready), .out_data({h_bid, h_bresp}));
  skid #(.W(88), .STAGES(HOST_PIPE)) u_har (.clk(clk_main), .rst(rst_main),
    .in_valid(h_arvalid), .in_ready(h_arready), .in_data({h_arid, h_araddr, h_arlen}),
    .out_valid(ar_v), .out_ready(ar_r), .out_data({ar_id, ar_addr, ar_len}));
  skid #(.W(531), .STAGES(HOST_PIPE)) u_hr (.clk(clk_main), .rst(rst_main),
    .in_valid(r_v), .in_ready(r_r), .in_data({r_id, r_resp, r_last, r_data}),
    .out_valid(h_rvalid), .out_ready(h_rready), .out_data({h_rid, h_rresp, h_rlast, h_rdata}));

  logic maw_v, maw_r, mw_v, mw_r, mar_v, mar_r, mb_v, mb_r, mr_v, mr_r;
  wr_t  mw;
  rd_t  mr;
  ack_t mb;
  rsp_t md;
  logic [ADDR_W-7:0] aw_line, ar_line;
  logic soc_busy, clr_start, clr_busy;
  logic [ADDR_W-1:6] clr_line;
  logic [31:0]       clr_n;

  f2_mem u_mem (
    .clk(clk_main), .rst(rst_main), .ddr_ready(ddr_ready), .soc_off(link_rst), .soc_busy(soc_busy),
    .clr_start(clr_start), .clr_line(clr_line), .clr_n(clr_n), .clr_busy(clr_busy),
    .h_awvalid(aw_v), .h_awready(aw_r), .h_awid(aw_id), .h_awaddr(aw_addr),
    .h_wvalid(w_v), .h_wready(w_r), .h_wdata(w_data), .h_wstrb(w_strb), .h_wlast(w_last),
    .h_bvalid(b_v), .h_bready(b_r), .h_bid(b_id), .h_bresp(b_resp),
    .h_arvalid(ar_v), .h_arready(ar_r), .h_arid(ar_id), .h_araddr(ar_addr), .h_arlen(ar_len),
    .h_rvalid(r_v), .h_rready(r_r), .h_rid(r_id), .h_rdata(r_data), .h_rresp(r_resp), .h_rlast(r_last),
    .s_wr_valid(sw_v), .s_wr_ready(sw_r), .s_wr(sw),
    .s_rd_valid(sr_v), .s_rd_ready(sr_r), .s_rd(sr),
    .s_ack_valid(sb_v), .s_ack_ready(sb_r), .s_ack(sb),
    .s_rsp_valid(sd_v), .s_rsp_ready(sd_r), .s_rsp(sd),
    .d_awvalid(maw_v), .d_awready(maw_r), .d_wvalid(mw_v), .d_wready(mw_r), .d_wr(mw),
    .d_arvalid(mar_v), .d_arready(mar_r), .d_rd(mr),
    .d_bvalid(mb_v), .d_bready(mb_r), .d_ack(mb),
    .d_rvalid(mr_v), .d_rready(mr_r), .d_rsp(md));

  skid #(.W(ADDR_W + 10), .STAGES(DDR_PIPE)) u_daw (.clk(clk_main), .rst(rst_main),
    .in_valid(maw_v), .in_ready(maw_r), .in_data({mw.line, mw.id}),
    .out_valid(d_awvalid), .out_ready(d_awready), .out_data({aw_line, d_awid}));
  skid #(.W(576), .STAGES(DDR_PIPE)) u_dw (.clk(clk_main), .rst(rst_main),
    .in_valid(mw_v), .in_ready(mw_r), .in_data({mw.data, mw.strb}),
    .out_valid(d_wvalid), .out_ready(d_wready), .out_data({d_wdata, d_wstrb}));
  skid #(.W(ADDR_W + 10), .STAGES(DDR_PIPE)) u_dar (.clk(clk_main), .rst(rst_main),
    .in_valid(mar_v), .in_ready(mar_r), .in_data(mr),
    .out_valid(d_arvalid), .out_ready(d_arready), .out_data({ar_line, d_arid}));
  skid #(.W($bits(ack_t)), .STAGES(DDR_PIPE)) u_db (.clk(clk_main), .rst(rst_main),
    .in_valid(d_bvalid), .in_ready(d_bready), .in_data({d_bid, d_bresp}),
    .out_valid(mb_v), .out_ready(mb_r), .out_data(mb));
  skid #(.W($bits(rsp_t)), .STAGES(DDR_PIPE)) u_dr (.clk(clk_main), .rst(rst_main),
    .in_valid(d_rvalid), .in_ready(d_rready), .in_data({d_rid, d_rresp, d_rdata}),
    .out_valid(mr_v), .out_ready(mr_r), .out_data(md));

  assign d_awaddr = 64'({aw_line, 6'b0});
  assign d_araddr = 64'({ar_line, 6'b0});

  // --------------------------------------------------------------------------
  // Events and status to the host
  // --------------------------------------------------------------------------
  logic [47:0] cycle;
  logic [10:0] tick;                    // no reset: the clock is measured before a run
  logic        lost, ev_room, ev_valid, ev_ready;
  event_t      ev_in, ev;
  wire         ev_push = console_valid || mark_valid;

  assign ev_in = '{mark: mark_valid, cycle: cycle, value: mark_valid ? mark_value : 32'(console_byte)};

  always_ff @(posedge clk_soc) begin
    tick <= tick + 1'b1;
    if (rst_soc) begin
      cycle <= '0;
      lost  <= 1'b0;
    end else begin
      cycle <= cycle + 1'b1;
      if (ev_push && !ev_room) lost <= 1'b1;
    end
  end

  async_fifo #(.W($bits(event_t)), .DEPTH(EV_DEPTH)) u_ev (
    .wr_clk(clk_soc),  .wr_rst(rst_soc),  .wr_valid(ev_push && !rst_soc), .wr_ready(ev_room), .wr_data(ev_in),
    .rd_clk(clk_main), .rd_rst(link_rst), .rd_valid(ev_valid), .rd_ready(ev_ready), .rd_data(ev));

  (* ASYNC_REG = "TRUE" *) logic [3:0] st1, st2;
  always_ff @(posedge clk_main) begin
    st1 <= {locked, halt, lost, tick[10]};
    st2 <= st1;
  end

  f2_regs u_regs (
    .clk(clk_main), .rst(rst_main),
    .awvalid(o_awvalid), .awready(o_awready), .awaddr(o_awaddr),
    .wvalid(o_wvalid), .wready(o_wready), .wdata(o_wdata), .bvalid(o_bvalid), .bready(o_bready),
    .arvalid(o_arvalid), .arready(o_arready), .araddr(o_araddr),
    .rvalid(o_rvalid), .rready(o_rready), .rdata(o_rdata),
    .clr_start(clr_start), .clr_line(clr_line), .clr_n(clr_n), .clr_busy(clr_busy),
    .run(run), .slow(slow), .ddr_ready(ddr_ready), .locked(st2[3]), .soc_busy(soc_busy),
    .soc_halt(st2[2]), .ev_lost(st2[1]), .soc_tick(st2[0]),
    .rd_err(sd_v && sd_r && sd.resp != 0), .exit_code(exit_code),
    .ev_valid(ev_valid), .ev_ready(ev_ready), .ev(ev));

endmodule
