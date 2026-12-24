// cl_soc.sv
// The AWS F2 custom logic: f2_soc between the shell's PCIS and OCL ports and
// AWS's DDR controller (sh_ddr). cl_ports.vh and sh_ddr come from the AWS kit
// (fpga/setup.sh). The shell's other ports are tied off.

module cl_soc #(
  parameter real SOC_DIV = 20.0         // SoC clock = 1000 MHz / SOC_DIV
)(
  `include "cl_ports.vh"
);

  `include "cl_id_defines.vh"
  `include "cl_soc_defines.vh"

  assign cl_sh_id0 = `CL_SH_ID0;
  assign cl_sh_id1 = `CL_SH_ID1;

  // The shell's reset, registered
  logic rst_q, rst_main;
  always_ff @(posedge clk_main_a0) begin
    rst_q    <= !rst_main_n;
    rst_main <= rst_q;
  end

  // Function-level reset: acknowledge it
  logic flr_q;
  always_ff @(posedge clk_main_a0)
    if (rst_main) begin
      flr_q          <= 1'b0;
      cl_sh_flr_done <= 1'b0;
    end else begin
      flr_q          <= sh_cl_flr_assert;
      cl_sh_flr_done <= flr_q && !cl_sh_flr_done;
    end

  logic clk_soc, locked, slow, ddr_ready;

  soc_clk #(.DIV(SOC_DIV)) u_clk (
    .clk_100 (clk_hbm_ref),
    .rst     (1'b0),                    // runs from configuration on
    .slow    (slow),
    .clk     (clk_soc),
    .locked  (locked)
  );

  logic         d_awvalid, d_awready, d_wvalid, d_wready, d_bvalid, d_bready;
  logic         d_arvalid, d_arready, d_rvalid, d_rready;
  logic [63:0]  d_awaddr, d_araddr, d_wstrb;
  logic [15:0]  d_awid, d_arid, d_bid, d_rid;
  logic [511:0] d_wdata, d_rdata;
  logic [1:0]   d_bresp, d_rresp;

  f2_soc u_f2 (
    .clk_main  (clk_main_a0),
    .rst_main  (rst_main),
    .clk_soc   (clk_soc),
    .locked    (locked),
    .slow      (slow),
    .ddr_ready (ddr_ready),

    .h_awvalid (sh_cl_dma_pcis_awvalid), .h_awready (cl_sh_dma_pcis_awready),
    .h_awid    (sh_cl_dma_pcis_awid),    .h_awaddr  (sh_cl_dma_pcis_awaddr),
    .h_wvalid  (sh_cl_dma_pcis_wvalid),  .h_wready  (cl_sh_dma_pcis_wready),
    .h_wdata   (sh_cl_dma_pcis_wdata),   .h_wstrb   (sh_cl_dma_pcis_wstrb),
    .h_wlast   (sh_cl_dma_pcis_wlast),
    .h_bvalid  (cl_sh_dma_pcis_bvalid),  .h_bready  (sh_cl_dma_pcis_bready),
    .h_bid     (cl_sh_dma_pcis_bid),     .h_bresp   (cl_sh_dma_pcis_bresp),
    .h_arvalid (sh_cl_dma_pcis_arvalid), .h_arready (cl_sh_dma_pcis_arready),
    .h_arid    (sh_cl_dma_pcis_arid),    .h_araddr  (sh_cl_dma_pcis_araddr),
    .h_arlen   (sh_cl_dma_pcis_arlen),
    .h_rvalid  (cl_sh_dma_pcis_rvalid),  .h_rready  (sh_cl_dma_pcis_rready),
    .h_rid     (cl_sh_dma_pcis_rid),     .h_rdata   (cl_sh_dma_pcis_rdata),
    .h_rresp   (cl_sh_dma_pcis_rresp),   .h_rlast   (cl_sh_dma_pcis_rlast),

    .o_awvalid (ocl_cl_awvalid), .o_awready (cl_ocl_awready), .o_awaddr (ocl_cl_awaddr),
    .o_wvalid  (ocl_cl_wvalid),  .o_wready  (cl_ocl_wready),  .o_wdata  (ocl_cl_wdata),
    .o_bvalid  (cl_ocl_bvalid),  .o_bready  (ocl_cl_bready),
    .o_arvalid (ocl_cl_arvalid), .o_arready (cl_ocl_arready), .o_araddr (ocl_cl_araddr),
    .o_rvalid  (cl_ocl_rvalid),  .o_rready  (ocl_cl_rready),  .o_rdata  (cl_ocl_rdata),

    .d_awvalid, .d_awready, .d_awaddr, .d_awid,
    .d_wvalid, .d_wready, .d_wdata, .d_wstrb,
    .d_bvalid, .d_bready, .d_bid, .d_bresp,
    .d_arvalid, .d_arready, .d_araddr, .d_arid,
    .d_rvalid, .d_rready, .d_rid, .d_rresp, .d_rdata
  );

  assign cl_ocl_bresp         = '0;
  assign cl_ocl_rresp         = '0;
  assign cl_sh_dma_pcis_ruser = '0;
  assign cl_sh_dma_wr_full    = 1'b0;
  assign cl_sh_dma_rd_full    = 1'b0;

  // --------------------------------------------------------------------------
  // DDR. The shell calibrates it through the stat bus, which must be connected;
  // both cross dies, so they are registered. Reset by the shell's reset only.
  // --------------------------------------------------------------------------
  localparam int STAT_PIPE = 6;
  logic [41:0] stat_req [STAT_PIPE+1];
  logic [40:0] stat_ans [STAT_PIPE+1];
  (* ASYNC_REG = "TRUE" *) logic ready_1, ready_2;
  logic ddr_ready_raw;

  assign stat_req[0] = {sh_cl_ddr_stat_wr, sh_cl_ddr_stat_rd, sh_cl_ddr_stat_addr, sh_cl_ddr_stat_wdata};
  assign {cl_sh_ddr_stat_ack, cl_sh_ddr_stat_int, cl_sh_ddr_stat_rdata} = stat_ans[STAT_PIPE];
  assign ddr_ready = ready_2;

  always_ff @(posedge clk_main_a0) begin
    for (int i = 0; i < STAT_PIPE; i++) begin
      stat_req[i+1] <= rst_main ? '0 : stat_req[i];
      stat_ans[i+1] <= rst_main ? '0 : stat_ans[i];
    end
    ready_1 <= ddr_ready_raw;
    ready_2 <= ready_1;
  end

  sh_ddr #(.DDR_PRESENT(1)) SH_DDR (
    .clk                   (clk_main_a0),
    .rst_n                 (!rst_main),
    .stat_clk              (clk_main_a0),
    .stat_rst_n            (!rst_main),

    .CLK_DIMM_DP, .CLK_DIMM_DN, .M_ACT_N, .M_MA, .M_BA, .M_BG, .M_CKE, .M_ODT, .M_CS_N,
    .M_CLK_DN, .M_CLK_DP, .M_PAR, .M_DQ, .M_ECC, .M_DQS_DP, .M_DQS_DN,
    .cl_RST_DIMM_N         (RST_DIMM_N),

    .cl_sh_ddr_axi_awid    (d_awid),
    .cl_sh_ddr_axi_awaddr  (d_awaddr),
    .cl_sh_ddr_axi_awlen   (8'd0),
    .cl_sh_ddr_axi_awsize  (3'd6),
    .cl_sh_ddr_axi_awvalid (d_awvalid),
    .cl_sh_ddr_axi_awburst (2'b01),
    .cl_sh_ddr_axi_awuser  (1'b0),
    .cl_sh_ddr_axi_awready (d_awready),
    .cl_sh_ddr_axi_wdata   (d_wdata),
    .cl_sh_ddr_axi_wstrb   (d_wstrb),
    .cl_sh_ddr_axi_wlast   (1'b1),
    .cl_sh_ddr_axi_wvalid  (d_wvalid),
    .cl_sh_ddr_axi_wready  (d_wready),
    .cl_sh_ddr_axi_bid     (d_bid),
    .cl_sh_ddr_axi_bresp   (d_bresp),
    .cl_sh_ddr_axi_bvalid  (d_bvalid),
    .cl_sh_ddr_axi_bready  (d_bready),
    .cl_sh_ddr_axi_arid    (d_arid),
    .cl_sh_ddr_axi_araddr  (d_araddr),
    .cl_sh_ddr_axi_arlen   (8'd0),
    .cl_sh_ddr_axi_arsize  (3'd6),
    .cl_sh_ddr_axi_arvalid (d_arvalid),
    .cl_sh_ddr_axi_arburst (2'b01),
    .cl_sh_ddr_axi_aruser  (1'b0),
    .cl_sh_ddr_axi_arready (d_arready),
    .cl_sh_ddr_axi_rid     (d_rid),
    .cl_sh_ddr_axi_rdata   (d_rdata),
    .cl_sh_ddr_axi_rresp   (d_rresp),
    .cl_sh_ddr_axi_rlast   (),
    .cl_sh_ddr_axi_rvalid  (d_rvalid),
    .cl_sh_ddr_axi_rready  (d_rready),

    .sh_ddr_stat_bus_wr    (stat_req[STAT_PIPE][41]),
    .sh_ddr_stat_bus_rd    (stat_req[STAT_PIPE][40]),
    .sh_ddr_stat_bus_addr  (stat_req[STAT_PIPE][39:32]),
    .sh_ddr_stat_bus_wdata (stat_req[STAT_PIPE][31:0]),
    .sh_ddr_stat_bus_ack   (stat_ans[0][40]),
    .ddr_sh_stat_int       (stat_ans[0][39:32]),
    .sh_ddr_stat_bus_rdata (stat_ans[0][31:0]),
    .sh_cl_ddr_is_ready    (ddr_ready_raw)
  );

  // --------------------------------------------------------------------------
  // Not used
  // --------------------------------------------------------------------------
  assign cl_sh_status0       = '0;
  assign cl_sh_status1       = '0;
  assign cl_sh_status2       = '0;
  assign cl_sh_status_vled   = '0;
  assign cl_sh_apppf_irq_req = '0;
  assign tdo                 = 1'b0;

  assign cl_sh_pcim_awid = '0,    cl_sh_pcim_awaddr = '0, cl_sh_pcim_awlen = '0,  cl_sh_pcim_awsize = '0,
         cl_sh_pcim_awburst = '0, cl_sh_pcim_awcache = '0, cl_sh_pcim_awlock = '0, cl_sh_pcim_awprot = '0,
         cl_sh_pcim_awqos = '0,   cl_sh_pcim_awuser = '0, cl_sh_pcim_awvalid = '0,
         cl_sh_pcim_wid = '0,     cl_sh_pcim_wdata = '0,  cl_sh_pcim_wstrb = '0,  cl_sh_pcim_wlast = '0,
         cl_sh_pcim_wuser = '0,   cl_sh_pcim_wvalid = '0, cl_sh_pcim_bready = '0,
         cl_sh_pcim_arid = '0,    cl_sh_pcim_araddr = '0, cl_sh_pcim_arlen = '0,  cl_sh_pcim_arsize = '0,
         cl_sh_pcim_arburst = '0, cl_sh_pcim_arcache = '0, cl_sh_pcim_arlock = '0, cl_sh_pcim_arprot = '0,
         cl_sh_pcim_arqos = '0,   cl_sh_pcim_aruser = '0, cl_sh_pcim_arvalid = '0, cl_sh_pcim_rready = '0;

  assign cl_sda_awready = '0, cl_sda_wready = '0, cl_sda_bresp = '0, cl_sda_bvalid = '0,
         cl_sda_arready = '0, cl_sda_rdata = '0,  cl_sda_rresp = '0, cl_sda_rvalid = '0;

  assign hbm_apb_paddr_1 = '0,  hbm_apb_pprot_1 = '0,  hbm_apb_psel_1 = '0,  hbm_apb_penable_1 = '0,
         hbm_apb_pwrite_1 = '0, hbm_apb_pwdata_1 = '0, hbm_apb_pstrb_1 = '0, hbm_apb_pready_1 = '0,
         hbm_apb_prdata_1 = '0, hbm_apb_pslverr_1 = '0,
         hbm_apb_paddr_0 = '0,  hbm_apb_pprot_0 = '0,  hbm_apb_psel_0 = '0,  hbm_apb_penable_0 = '0,
         hbm_apb_pwrite_0 = '0, hbm_apb_pwdata_0 = '0, hbm_apb_pstrb_0 = '0, hbm_apb_pready_0 = '0,
         hbm_apb_prdata_0 = '0, hbm_apb_pslverr_0 = '0;

  assign PCIE_EP_TXP = '0, PCIE_EP_TXN = '0, PCIE_RP_PERSTN = '0, PCIE_RP_TXP = '0, PCIE_RP_TXN = '0;

endmodule
