// f2_tb.sv
// cl_soc with the shell's clocks. fpga/sim/f2_sim.cpp plays the shell: it
// drives PCIS and OCL from the host program's reads and writes.

module f2_tb #(
  parameter real SOC_DIV = 20.0
)(
  output logic         clk,
  input  logic         rst_n,
  input  logic         awvalid, wvalid, wlast, bready, arvalid, rready,
  output logic         awready, wready, bvalid, arready, rvalid, rlast,
  input  logic [15:0]  awid, arid,
  input  logic [63:0]  awaddr, araddr, wstrb,
  input  logic [7:0]   awlen, arlen,
  input  logic [511:0] wdata,
  output logic [15:0]  bid, rid,
  output logic [1:0]   bresp, rresp,
  output logic [511:0] rdata,
  input  logic         o_awvalid, o_wvalid, o_bready, o_arvalid, o_rready,
  output logic         o_awready, o_wready, o_bvalid, o_arready, o_rvalid,
  input  logic [31:0]  o_awaddr, o_wdata, o_araddr,
  output logic [31:0]  o_rdata
);
  timeunit 1ns; timeprecision 1ps;

  logic clk_100 = 1'b0;
  initial clk = 1'b0;
  always #2 clk = ~clk;                 // 250 MHz
  always #5 clk_100 = ~clk_100;

  // make f2-sim WAVE=1
  initial if ($test$plusargs("WAVE")) begin
    $dumpfile("f2.vcd");
    $dumpvars(0, f2_tb);
  end

  cl_soc #(.SOC_DIV(SOC_DIV)) CL (
    .clk_main_a0            (clk),
    .rst_main_n             (rst_n),
    .clk_hbm_ref            (clk_100),
    .sh_cl_flr_assert       (1'b0),
    .sh_cl_ddr_stat_addr    (8'd0),
    .sh_cl_ddr_stat_wdata   (32'd0),
    .sh_cl_ddr_stat_wr      (1'b0),
    .sh_cl_ddr_stat_rd      (1'b0),
    .sh_cl_dma_pcis_awvalid (awvalid),
    .cl_sh_dma_pcis_awready (awready),
    .sh_cl_dma_pcis_awid    (awid),
    .sh_cl_dma_pcis_awaddr  (awaddr),
    .sh_cl_dma_pcis_awlen   (awlen),
    .sh_cl_dma_pcis_awsize  (3'd6),
    .sh_cl_dma_pcis_wvalid  (wvalid),
    .cl_sh_dma_pcis_wready  (wready),
    .sh_cl_dma_pcis_wdata   (wdata),
    .sh_cl_dma_pcis_wstrb   (wstrb),
    .sh_cl_dma_pcis_wlast   (wlast),
    .cl_sh_dma_pcis_bvalid  (bvalid),
    .sh_cl_dma_pcis_bready  (bready),
    .cl_sh_dma_pcis_bid     (bid),
    .cl_sh_dma_pcis_bresp   (bresp),
    .sh_cl_dma_pcis_arvalid (arvalid),
    .cl_sh_dma_pcis_arready (arready),
    .sh_cl_dma_pcis_arid    (arid),
    .sh_cl_dma_pcis_araddr  (araddr),
    .sh_cl_dma_pcis_arlen   (arlen),
    .sh_cl_dma_pcis_arsize  (3'd6),
    .cl_sh_dma_pcis_rvalid  (rvalid),
    .sh_cl_dma_pcis_rready  (rready),
    .cl_sh_dma_pcis_rid     (rid),
    .cl_sh_dma_pcis_rdata   (rdata),
    .cl_sh_dma_pcis_rresp   (rresp),
    .cl_sh_dma_pcis_rlast   (rlast),
    .ocl_cl_awvalid         (o_awvalid),
    .cl_ocl_awready         (o_awready),
    .ocl_cl_awaddr          (o_awaddr),
    .ocl_cl_wvalid          (o_wvalid),
    .cl_ocl_wready          (o_wready),
    .ocl_cl_wdata           (o_wdata),
    .ocl_cl_wstrb           (4'hF),
    .cl_ocl_bvalid          (o_bvalid),
    .ocl_cl_bready          (o_bready),
    .ocl_cl_arvalid         (o_arvalid),
    .cl_ocl_arready         (o_arready),
    .ocl_cl_araddr          (o_araddr),
    .cl_ocl_rvalid          (o_rvalid),
    .ocl_cl_rready          (o_rready),
    .cl_ocl_rdata           (o_rdata)
  );

endmodule
