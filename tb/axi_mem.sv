// axi_mem.sv
// Memory behind the AXI port, for simulation (DDR on F2). Behavioral: not for
// synthesis. Sparse, so any 32-bit address is memory and reads 0 until written.
//
//   - takes one read and one write (AW + W together) per cycle, up to QUEUE of
//     each outstanding; gives one R and one B per cycle: 64 B/cycle each way
//     (only if QUEUE >= LATENCY: a master gets QUEUE / LATENCY beats per cycle)
//   - each answer is due LATENCY + random(0..JITTER) cycles after its request,
//     plus WR_DELAY for writes (DDR controllers serve reads ahead of buffered
//     writes); answers with the same id keep their order, others may pass
//   - a write takes effect when its B is sent and a read takes its data when
//     its R is sent, so a read that passes an earlier write reads stale data
//     (the masters' ordering rules must prevent that)
//   - single-beat transfers only (len = 0)

module axi_mem
  import soc_pkg::*;
#(
  parameter int LATENCY = 30,
  parameter int JITTER  = 0,
  parameter int WR_DELAY = 0,
  parameter int QUEUE   = 64
)(
  input  logic      clk,
  input  logic      rst,
  input  axi_req_t  req,
  output axi_resp_t resp
);

  localparam int WPB = AXI_STRB_W / 4;   // words per beat

  logic [31:0] mem [int unsigned];       // word index -> word

  typedef struct {
    axi_id_t     id;
    int unsigned addr;
    axi_data_t   data;
    axi_strb_t   strb;
    longint      due;
  } txn_t;

  txn_t   rq [$];
  txn_t   wq [$];
  longint now;
  longint last_r [axi_id_t];             // latest due time per id, to keep same-id order
  longint last_b [axi_id_t];

  axi_r_t r;
  axi_b_t b;
  logic   ar_rdy, aw_rdy;                // room in the queues, as of the last edge

  initial begin
    if (LATENCY < 1) $fatal(1, "axi_mem: LATENCY must be at least 1");
  end

  // Called by the testbench to load a program or data
  function automatic void write_word(int unsigned addr, logic [31:0] data);
    mem[addr >> 2] = data;
  endfunction

  function automatic logic [31:0] read_word(int unsigned addr);
    return mem.exists(addr >> 2) ? mem[addr >> 2] : 32'h0;
  endfunction

  function automatic axi_data_t read_beat(int unsigned addr);
    axi_data_t d;
    int unsigned base = addr & ~(32'(AXI_STRB_W - 1));
    for (int k = 0; k < WPB; k++) d[32*k +: 32] = read_word(base + 4*k);
    return d;
  endfunction

  function automatic void write_beat(int unsigned addr, axi_data_t data, axi_strb_t strb);
    int unsigned base = addr & ~(32'(AXI_STRB_W - 1));
    for (int k = 0; k < WPB; k++) begin
      if (strb[4*k +: 4] != 0) begin
        logic [31:0] w = read_word(base + 4*k);
        for (int j = 0; j < 4; j++)
          if (strb[4*k + j]) w[8*j +: 8] = data[32*k + 8*j +: 8];
        mem[(base + 4*k) >> 2] = w;
      end
    end
  endfunction

  function automatic longint due_time(axi_id_t id, ref longint last [axi_id_t], input int extra);
    longint t = now + longint'(LATENCY) + longint'(extra) + ((JITTER > 0) ? longint'($urandom_range(JITTER, 0)) : 0);
    if (last.exists(id) && last[id] > t) t = last[id];
    last[id] = t;
    return t;
  endfunction

  always_comb begin
    resp          = '0;
    resp.ar_ready = ar_rdy;
    resp.aw_ready = aw_rdy;
    resp.w_ready  = resp.aw_ready;
    resp.r        = r;
    resp.b        = b;
  end

  always @(posedge clk) begin
    if (rst) begin
      rq.delete();
      wq.delete();
      last_r.delete();
      last_b.delete();
      now = 0;
      r <= '0;
      b <= '0;
      ar_rdy <= 1'b0;
      aw_rdy <= 1'b0;
    end else begin
      automatic logic r_busy = r.valid && !req.r_ready;
      automatic logic b_busy = b.valid && !req.b_ready;

      // Requests
      if (req.ar.valid && ar_rdy) begin
        automatic txn_t t;
        if (req.ar.len != 0) $fatal(1, "axi_mem: bursts not supported yet");
        t.id = req.ar.id;  t.addr = req.ar.addr;  t.data = '0;  t.strb = '0;
        t.due = due_time(req.ar.id, last_r, 0);
        rq.push_back(t);
      end
      if (req.aw.valid && req.w.valid && aw_rdy) begin
        automatic txn_t t;
        if (req.aw.len != 0) $fatal(1, "axi_mem: bursts not supported yet");
        t.id = req.aw.id;  t.addr = req.aw.addr;  t.data = req.w.data;  t.strb = req.w.strb;
        t.due = due_time(req.aw.id, last_b, WR_DELAY);
        wq.push_back(t);
      end

      // Write answers first: a write takes effect when its B goes out
      if (!b_busy) begin
        b <= '0;
        foreach (wq[i]) begin
          if (wq[i].due <= now) begin
            write_beat(wq[i].addr, wq[i].data, wq[i].strb);
            b <= '{valid: 1'b1, id: wq[i].id, resp: 2'b00};
            wq.delete(i);
            break;
          end
        end
      end

      // Then read answers, with the data as of now
      if (!r_busy) begin
        r <= '0;
        foreach (rq[i]) begin
          if (rq[i].due <= now) begin
            r <= '{valid: 1'b1, id: rq[i].id, data: read_beat(rq[i].addr), resp: 2'b00, last: 1'b1};
            rq.delete(i);
            break;
          end
        end
      end

      ar_rdy <= rq.size() < QUEUE;
      aw_rdy <= wq.size() < QUEUE;
      now = now + 1;
    end
  end

endmodule
