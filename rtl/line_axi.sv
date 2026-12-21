// line_axi.sv
// A cache's line port (core_pkg line_req_t / line_resp_t) as an AXI master.
//
// The caches expect what line_mem gives: read answers in request order, and a
// read that sees every write sent before it. AXI gives neither for free:
//   - order: every read uses the same id, so the slave answers in order
//   - read after write: a read waits until every write is acknowledged (the
//     D-cache writes a victim back and may read the same line again later)
// A line is 16 bytes: one narrow beat on its lanes of the 64-byte bus.

module line_axi
  import core_pkg::*;
  import soc_pkg::*;
#(
  parameter int READS  = 8,              // reads outstanding at most
  parameter int WRITES = 8               // writes outstanding at most
)(
  input  logic       clk,
  input  logic       rst,

  input  line_req_t  req,
  output logic       req_ready,
  output line_resp_t resp,

  output axi_req_t   axi_req,
  input  axi_resp_t  axi_resp
);

  localparam int LANES  = AXI_STRB_W / LINE_BYTES;  // lines per beat
  localparam int LANE_W = $clog2(LANES);
  localparam int OFF_W  = $clog2(LINE_BYTES);
  localparam int RQ_W   = $clog2(READS);

  // Lane of each outstanding read, in order
  logic [LANE_W-1:0] lane_q [READS];
  logic [RQ_W-1:0]   rq_head, rq_tail;
  logic [RQ_W:0]     reads;
  logic [$clog2(WRITES+1)-1:0] writes;

  wire is_rd = req.valid && !req.we;
  wire is_wr = req.valid &&  req.we;
  wire [LANE_W-1:0] lane = req.addr[OFF_W +: LANE_W];

  always_comb begin
    axi_req = '0;
    axi_req.ar.valid = is_rd && writes == 0 && reads != (RQ_W+1)'(READS);
    axi_req.ar.addr  = {req.addr[31:OFF_W], OFF_W'(0)};
    axi_req.ar.size  = 3'(OFF_W);
    axi_req.aw.valid = is_wr && writes != $bits(writes)'(WRITES);
    axi_req.aw.addr  = {req.addr[31:OFF_W], OFF_W'(0)};
    axi_req.aw.size  = 3'(OFF_W);
    axi_req.w.valid  = axi_req.aw.valid;
    axi_req.w.data   = {LANES{req.wdata}};
    axi_req.w.strb   = axi_strb_t'({LINE_BYTES{1'b1}}) << (LINE_BYTES * lane);
    axi_req.w.last   = 1'b1;
    axi_req.r_ready  = 1'b1;                 // the caches take every answer
    axi_req.b_ready  = 1'b1;
  end

  wire ar_fire = axi_req.ar.valid && axi_resp.ar_ready;
  wire aw_fire = axi_req.aw.valid && axi_resp.aw_ready && axi_resp.w_ready;
  wire r_fire  = axi_resp.r.valid;
  wire b_fire  = axi_resp.b.valid;

  assign req_ready = is_rd ? ar_fire : is_wr ? aw_fire : 1'b1;

  assign resp.valid = r_fire;
  assign resp.rdata = axi_resp.r.data[8*LINE_BYTES*lane_q[rq_head] +: 8*LINE_BYTES];

  always_ff @(posedge clk) begin
    if (rst) begin
      rq_head <= '0;
      rq_tail <= '0;
      reads   <= '0;
      writes  <= '0;
    end else begin
      if (ar_fire) begin
        lane_q[rq_tail] <= lane;
        rq_tail <= rq_tail + 1'b1;
      end
      if (r_fire) rq_head <= rq_head + 1'b1;
      reads  <= reads  + (RQ_W+1)'(ar_fire) - (RQ_W+1)'(r_fire);
      writes <= writes + $bits(writes)'(aw_fire) - $bits(writes)'(b_fire);
    end
  end

endmodule
