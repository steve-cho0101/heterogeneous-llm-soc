// word_axi.sv
// The core's uncached data path (core_pkg mem_req_t / mem_resp_t) as an AXI
// master: one narrow beat per access, on its lanes of the 64-byte bus.
//
// Reads use the core's id (its load-queue slot) as the AXI id, so answers may
// come back out of order, as the LSQ allows. Two ordering rules:
//   - a read waits until every write is acknowledged: the LSQ counts a store
//     as done once it is accepted, and AXI does not order a read behind an
//     earlier write
//   - an MMIO write (a command) waits until every earlier write is
//     acknowledged, so the data a command uses is in memory before the unit
//     sees the command

module word_axi
  import core_pkg::*;
  import soc_pkg::*;
#(
  parameter int WRITES = 8               // writes outstanding at most
)(
  input  logic      clk,
  input  logic      rst,

  input  mem_req_t  req,
  output logic      req_ready,
  output mem_resp_t resp,
  input  logic      resp_ready,

  output axi_req_t  axi_req,
  input  axi_resp_t axi_resp
);

  localparam int LANES  = AXI_STRB_W / 4;   // words per beat
  localparam int LANE_W = $clog2(LANES);

  logic [LANE_W-1:0] lane_of [1 << MEM_ID_W];  // word lane of each id's read
  logic [$clog2(WRITES+1)-1:0] writes;

  wire is_rd = req.valid && !req.we;
  wire is_wr = req.valid &&  req.we;
  wire [LANE_W-1:0] lane = req.addr[2 +: LANE_W];

  always_comb begin
    axi_req = '0;
    axi_req.ar.valid = is_rd && writes == 0;
    axi_req.ar.id    = axi_id_t'(req.id);
    axi_req.ar.addr  = {req.addr[31:2], 2'b00};
    axi_req.ar.size  = 3'd2;
    axi_req.aw.valid = is_wr && writes != $bits(writes)'(WRITES) && (!is_mmio(req.addr) || writes == 0);
    axi_req.aw.addr  = {req.addr[31:2], 2'b00};
    axi_req.aw.size  = 3'd2;
    axi_req.w.valid  = axi_req.aw.valid;
    axi_req.w.data   = {LANES{req.wdata}};
    axi_req.w.strb   = axi_strb_t'(req.be) << (4 * lane);
    axi_req.w.last   = 1'b1;
    axi_req.r_ready  = resp_ready;
    axi_req.b_ready  = 1'b1;
  end

  wire ar_fire = axi_req.ar.valid && axi_resp.ar_ready;
  wire aw_fire = axi_req.aw.valid && axi_resp.aw_ready && axi_resp.w_ready;
  wire b_fire  = axi_resp.b.valid;

  assign req_ready = is_rd ? ar_fire : is_wr ? aw_fire : 1'b1;

  wire mem_id_t r_id = mem_id_t'(axi_resp.r.id);
  assign resp.valid = axi_resp.r.valid;
  assign resp.id    = r_id;
  assign resp.rdata = axi_resp.r.data[32*lane_of[r_id] +: 32];

  always_ff @(posedge clk) begin
    if (rst) begin
      writes <= '0;
    end else begin
      if (ar_fire) lane_of[req.id] <= lane;
      writes <= writes + $bits(writes)'(aw_fire) - $bits(writes)'(b_fire);
    end
  end

endmodule
