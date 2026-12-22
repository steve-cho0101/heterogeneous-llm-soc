// soc_top.sv
//
//   core --imem--> icache --> line_axi ------------------------------+
//   core --dmem--> dmem_router --> dcache --> line_axi --------------+
//                       \--> word_axi --> uc_demux --> mem ----------+--> axi_arbiter --> AXI port
//                                            |   \--> error (0)      |     (memory: tb/axi_mem.sv
//                                            \--> mmio               |      in simulation, DDR on F2)
//                                                  |  units' registers
//                                                  +--> copy_engine --+   (DMA: a master)
//                                                  +--> npu ----------+   (with its own DMA)
//                                                  +--> vpu ----------+   (with its own DMA)
//
// The core and caches are used unchanged from core/. A store to TOHOST_ADDR
// ends the program; the value stored is the exit code (0 = pass).

module soc_top
  import core_pkg::*;
  import soc_pkg::*;
#(
  parameter int PRED     = PRED_TAGE,     // branch predictor (core_pkg::PRED_*)
  parameter int IC_BYTES = ICACHE_BYTES,
  parameter int DC_BYTES = DCACHE_BYTES,
  parameter int MSHRS    = DCACHE_MSHRS,
  parameter int WIDTH    = 2,
  parameter int MMIO_LAT = 2              // cycles before an MMIO read takes its value
)(
  input  logic          clk,
  input  logic          rst,

  output axi_req_t      m_axi_req,
  input  axi_resp_t     m_axi_resp,

  output logic          halt,
  output word_t         exit_code,
  output commit_trace_t [WIDTH-1:0] trace,
  output cache_stats_t  ic_stats,
  output cache_stats_t  dc_stats,

  output logic          console_valid,  // MMIO system block outputs
  output logic [7:0]    console_byte,
  output logic          mark_valid,
  output logic [31:0]   mark_value
);

  // Core
  mem_req_t   imem_req,  dmem_req;
  logic       imem_req_ready, dmem_req_ready;
  imem_resp_t imem_resp;
  mem_resp_t  dmem_resp;

  core_top #(.PRED(PRED), .WIDTH(WIDTH)) u_core (
    .clk            (clk),
    .rst            (rst),
    .imem_req       (imem_req),
    .imem_req_ready (imem_req_ready),
    .imem_resp      (imem_resp),
    .dmem_req       (dmem_req),
    .dmem_req_ready (dmem_req_ready),
    .dmem_resp      (dmem_resp),
    .trace          (trace)
  );

  // Instruction side
  line_req_t  ic_m_req;
  logic       ic_m_ready;
  line_resp_t ic_m_resp;

  icache #(.BYTES(IC_BYTES)) u_icache (
    .clk         (clk),
    .rst         (rst),
    .req         (imem_req),
    .req_ready   (imem_req_ready),
    .resp        (imem_resp),
    .m_req       (ic_m_req),
    .m_req_ready (ic_m_ready),
    .m_resp      (ic_m_resp),
    .stats       (ic_stats)
  );

  // Data side
  mem_req_t  dc_req,  uc_req;
  logic      dc_req_ready, uc_req_ready, uc_resp_ready;
  mem_resp_t dc_resp, uc_resp;

  dmem_router u_router (
    .clk           (clk),
    .rst           (rst),
    .req           (dmem_req),
    .req_ready     (dmem_req_ready),
    .resp          (dmem_resp),
    .dc_req        (dc_req),
    .dc_req_ready  (dc_req_ready),
    .dc_resp       (dc_resp),
    .uc_req        (uc_req),
    .uc_req_ready  (uc_req_ready),
    .uc_resp       (uc_resp),
    .uc_resp_ready (uc_resp_ready)
  );

  line_req_t  dc_m_req;
  logic       dc_m_ready;
  line_resp_t dc_m_resp;

  dcache #(.BYTES(DC_BYTES), .MSHRS(MSHRS)) u_dcache (
    .clk         (clk),
    .rst         (rst),
    .req         (dc_req),
    .req_ready   (dc_req_ready),
    .resp        (dc_resp),
    .m_req       (dc_m_req),
    .m_req_ready (dc_m_ready),
    .m_resp      (dc_m_resp),
    .stats       (dc_stats)
  );

  // AXI masters: 0 I-cache, 1 D-cache, 2 uncached (shared range), 3 copy engine, 4 NPU, 5 VPU
  localparam int M = 6;
  axi_req_t  axi_req  [M];
  axi_resp_t axi_resp [M];

  line_axi u_ic_axi (
    .clk       (clk),
    .rst       (rst),
    .req       (ic_m_req),
    .req_ready (ic_m_ready),
    .resp      (ic_m_resp),
    .axi_req   (axi_req[0]),
    .axi_resp  (axi_resp[0])
  );

  line_axi u_dc_axi (
    .clk       (clk),
    .rst       (rst),
    .req       (dc_m_req),
    .req_ready (dc_m_ready),
    .resp      (dc_m_resp),
    .axi_req   (axi_req[1]),
    .axi_resp  (axi_resp[1])
  );

  axi_req_t  uc_axi_req,  mmio_axi_req;
  axi_resp_t uc_axi_resp, mmio_axi_resp;

  word_axi u_uc_axi (
    .clk        (clk),
    .rst        (rst),
    .req        (uc_req),
    .req_ready  (uc_req_ready),
    .resp       (uc_resp),
    .resp_ready (uc_resp_ready),
    .axi_req    (uc_axi_req),
    .axi_resp   (uc_axi_resp)
  );

  uc_demux u_demux (
    .clk       (clk),
    .rst       (rst),
    .m_req     (uc_axi_req),
    .m_resp    (uc_axi_resp),
    .mmio_req  (mmio_axi_req),
    .mmio_resp (mmio_axi_resp),
    .mem_req   (axi_req[2]),
    .mem_resp  (axi_resp[2])
  );

  // MMIO and the units
  reg_req_t    unit_req  [UNITS];
  reg_resp_t   unit_resp [UNITS];
  logic [31:0] done_all  [UNITS];

  mmio #(.READ_LAT(MMIO_LAT)) u_mmio (
    .clk           (clk),
    .rst           (rst),
    .axi_req       (mmio_axi_req),
    .axi_resp      (mmio_axi_resp),
    .unit_req      (unit_req),
    .unit_resp     (unit_resp),
    .console_valid (console_valid),
    .console_byte  (console_byte),
    .mark_valid    (mark_valid),
    .mark_value    (mark_value)
  );

  copy_engine u_copy (
    .clk        (clk),
    .rst        (rst),
    .reg_req    (unit_req[UNIT_COPY]),
    .reg_resp   (unit_resp[UNIT_COPY]),
    .done_all   (done_all),
    .done_count (done_all[UNIT_COPY]),
    .axi_req    (axi_req[3]),
    .axi_resp   (axi_resp[3])
  );

  npu u_npu (
    .clk        (clk),
    .rst        (rst),
    .reg_req    (unit_req[UNIT_NPU]),
    .reg_resp   (unit_resp[UNIT_NPU]),
    .done_all   (done_all),
    .done_count (done_all[UNIT_NPU]),
    .axi_req    (axi_req[4]),
    .axi_resp   (axi_resp[4])
  );

  vpu u_vpu (
    .clk        (clk),
    .rst        (rst),
    .reg_req    (unit_req[UNIT_VPU]),
    .reg_resp   (unit_resp[UNIT_VPU]),
    .done_all   (done_all),
    .done_count (done_all[UNIT_VPU]),
    .axi_req    (axi_req[5]),
    .axi_resp   (axi_resp[5])
  );

  // The system block (window 0) has no command queue: it reads 0 there
  for (genvar k = 0; k < UNITS; k++) begin : g_absent
    if (k == 0) begin : g
      assign unit_resp[k] = '{ready: 1'b1, rdata: '0};
      assign done_all[k]  = '0;
    end
  end

  axi_arbiter #(.N(M)) u_arb (
    .clk    (clk),
    .rst    (rst),
    .m_req  (axi_req),
    .m_resp (axi_resp),
    .s_req  (m_axi_req),
    .s_resp (m_axi_resp)
  );

  // Test exit: a store to TOHOST_ADDR
  always_ff @(posedge clk) begin
    if (rst) begin
      halt      <= 1'b0;
      exit_code <= '0;
    end else if (dmem_req.valid && dmem_req_ready && dmem_req.we && dmem_req.addr == TOHOST_ADDR) begin
      halt      <= 1'b1;
      exit_code <= dmem_req.wdata;
    end
  end

endmodule
