// soc_top.sv
// The core behind AXI (build step 1):
//
//   core --imem--> icache --line--> line_axi ----------+
//   core --dmem--> dmem_router --> dcache --line--> line_axi --+--> axi_arbiter --> AXI port
//                              \-> word_axi (uncached) -------+      (memory: tb/axi_mem.sv
//                                                                    in simulation, DDR on F2)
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
  parameter int WIDTH    = 2
)(
  input  logic          clk,
  input  logic          rst,

  output axi_req_t      m_axi_req,
  input  axi_resp_t     m_axi_resp,

  output logic          halt,
  output word_t         exit_code,
  output commit_trace_t [WIDTH-1:0] trace,
  output cache_stats_t  ic_stats,
  output cache_stats_t  dc_stats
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

  // AXI masters: 0 I-cache, 1 D-cache, 2 uncached
  localparam int M = 3;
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

  word_axi u_uc_axi (
    .clk        (clk),
    .rst        (rst),
    .req        (uc_req),
    .req_ready  (uc_req_ready),
    .resp       (uc_resp),
    .resp_ready (uc_resp_ready),
    .axi_req    (axi_req[2]),
    .axi_resp   (axi_resp[2])
  );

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
