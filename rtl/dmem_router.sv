// dmem_router.sv
// In front of the D-cache: sends the cacheable range (below RAM_BYTES, which
// is what the D-cache caches) to the D-cache and the rest down the uncached
// path. A store to TOHOST_ADDR is taken and dropped (soc_top watches for it).
//
// The core's response port has no ready, so the two answer streams merge
// here: the D-cache's go straight through; uncached answers wait in a queue
// and go in cycles the D-cache leaves free. At most 1 << MEM_ID_W reads are
// outstanding (one per load-queue slot), so the queue never overflows.

module dmem_router
  import core_pkg::*;
(
  input  logic      clk,
  input  logic      rst,

  // Core
  input  mem_req_t  req,
  output logic      req_ready,
  output mem_resp_t resp,

  // D-cache
  output mem_req_t  dc_req,
  input  logic      dc_req_ready,
  input  mem_resp_t dc_resp,

  // Uncached path
  output mem_req_t  uc_req,
  input  logic      uc_req_ready,
  input  mem_resp_t uc_resp,
  output logic      uc_resp_ready
);

  localparam int Q   = 1 << MEM_ID_W;
  localparam int Q_W = MEM_ID_W;

  wire cached = req.addr < RAM_BYTES;
  wire tohost = req.we && req.addr == TOHOST_ADDR;

  always_comb begin
    dc_req       = req;
    dc_req.valid = req.valid && cached;
    uc_req       = req;
    uc_req.valid = req.valid && !cached && !tohost;
  end

  assign req_ready = cached ? dc_req_ready : tohost ? 1'b1 : uc_req_ready;

  // Uncached answers
  mem_resp_t       q [Q];
  logic [Q_W-1:0]  head, tail;
  logic [Q_W:0]    count;

  wire push = uc_resp.valid && uc_resp_ready;
  wire pop  = count != 0 && !dc_resp.valid;
  assign uc_resp_ready = count != (Q_W+1)'(Q);

  always_comb begin
    resp = dc_resp;
    if (!dc_resp.valid && count != 0) resp = q[head];
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      head  <= '0;
      tail  <= '0;
      count <= '0;
    end else begin
      if (push) begin
        q[tail] <= uc_resp;
        tail    <= tail + 1'b1;
      end
      if (pop) head <= head + 1'b1;
      count <= count + (Q_W+1)'(push) - (Q_W+1)'(pop);
    end
  end

endmodule
