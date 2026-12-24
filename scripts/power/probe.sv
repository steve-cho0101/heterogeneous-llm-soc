// probe.sv - records the ports of the core, NPU and VPU every cycle, for the
// gate-level replay (scripts/power/gatesim.cpp). Bound into the testbench only
// in the power build (scripts/power/run.py); probe.cpp writes the files.

module port_probe #(
  parameter int ID = 0,
  parameter int NI = 1,
  parameter int NO = 1
)(
  input logic          clk,
  input logic          busy,
  input logic [NI-1:0] i,
  input logic [NO-1:0] o
);
  import "DPI-C" function void port_dump(input int id, input int busy, input int ni, input int no,
                                         input bit [1023:0] i, input bit [1023:0] o);
  // Values before the edge: the inputs and outputs of the cycle that ends here
  always @(posedge clk) port_dump(ID, 32'(busy), NI, NO, 1024'(i), 1024'(o));
endmodule

// Memory traffic at the AXI port: transfers and bytes, and accesses to the caches
module mem_probe
  import soc_pkg::*;
  import core_pkg::*;
(
  input logic      clk,
  input logic      rst,
  input axi_req_t  req,
  input axi_resp_t resp,
  input logic      mark,
  input logic [31:0] mark_value,
  input logic      ic,
  input logic      dc
);
  longint cyc = 0, rd = 0, rd_b = 0, wr = 0, wr_b = 0, n_ic = 0, n_dc = 0;
  always @(posedge clk) begin
    cyc <= cyc + 1;                       // the record's cycle number
    if (!rst) begin
      if (req.ar.valid && resp.ar_ready) begin rd <= rd + 1; rd_b <= rd_b + (64'd1 << req.ar.size); end
      if (req.aw.valid && resp.aw_ready) begin wr <= wr + 1; wr_b <= wr_b + 64'($countones(req.w.strb)); end
      n_ic <= n_ic + 64'(ic);
      n_dc <= n_dc + 64'(dc);
      if (mark || cyc % 50000 == 0)
        $display("MEM %0d %0d rd=%0d rd_b=%0d wr=%0d wr_b=%0d ic=%0d dc=%0d", mark ? $signed(mark_value) : -2,
                 cyc, rd, rd_b, wr, wr_b, n_ic, n_dc);
    end
  end
endmodule

bind soc_tb port_probe #(.ID(0), .NI(1+1+$bits(dut.imem_resp)+1+$bits(dut.dmem_resp)+1+$bits(dut.uc_resp)+1),
                         .NO($bits(dut.imem_req)*3+$bits(dut.trace))) u_probe_core (
  .clk (clk), .busy (1'b1),
  .i ({rst, dut.imem_req_ready, dut.imem_resp, dut.dmem_req_ready, dut.dmem_resp, dut.uc_req_ready, dut.uc_resp, dut.uc_wack}),
  .o ({dut.imem_req, dut.dmem_req, dut.uc_req, dut.trace}));

bind soc_tb port_probe #(.ID(1), .NI(1+46+128+538), .NO(33+32+684)) u_probe_npu (
  .clk (clk), .busy (dut.u_npu.busy),
  .i ({rst, dut.unit_req[1], dut.done_all[0], dut.done_all[1], dut.done_all[2], dut.done_all[3], dut.axi_resp[4]}),
  .o ({dut.unit_resp[1], dut.done_all[1], dut.axi_req[4]}));

bind soc_tb port_probe #(.ID(2), .NI(1+46+128+538), .NO(33+32+684)) u_probe_vpu (
  .clk (clk), .busy (dut.u_vpu.busy),
  .i ({rst, dut.unit_req[2], dut.done_all[0], dut.done_all[1], dut.done_all[2], dut.done_all[3], dut.axi_resp[5]}),
  .o ({dut.unit_resp[2], dut.done_all[2], dut.axi_req[5]}));

bind soc_tb mem_probe u_probe_mem (.clk (clk), .rst (rst), .req (axi_req), .resp (axi_resp),
  .mark (mark_valid), .mark_value (mark_value),
  .ic (dut.imem_req.valid && dut.imem_req_ready), .dc (dut.dmem_req.valid && dut.dmem_req_ready));
