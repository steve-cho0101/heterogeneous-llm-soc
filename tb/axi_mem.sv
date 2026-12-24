// axi_mem.sv
// Memory behind the AXI port, for simulation (DDR on a real chip). Behavioral: not for
// synthesis. Any 32-bit address is memory and reads 0 until written: 4 KiB pages
// are taken from a pool of MEM_MB on the first write.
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
//   - +DRAM: DDR4 or DDR5 timing instead of LATENCY, JITTER and WR_DELAY (dram.sv).
//     The queues, the 64 B/cycle port and the ordering rules stay the same.

module axi_mem
  import soc_pkg::*;
#(
  parameter int LATENCY = 30,
  parameter int JITTER  = 0,
  parameter int WR_DELAY = 0,
  parameter int QUEUE   = 64,
  parameter int MEM_MB  = 64          // a power of two
)(
  input  logic      clk,
  input  logic      rst,
  input  axi_req_t  req,
  output axi_resp_t resp
);

  localparam int PAGES = 256 * MEM_MB, PW = $clog2(PAGES);
  axi_data_t       pool [PAGES * 64];
  logic [PW-1:0]   pages [int unsigned];     // address / 4 KiB -> page of the pool
  int              n_pages = 0;
  int unsigned     rd_tag = '1;              // the page last read
  logic [PW-1:0]   rd_page;

  typedef struct {
    axi_id_t     id;
    int unsigned addr;
    axi_data_t   data;
    axi_strb_t   strb;
    longint      due;
    logic [9:0]  tag;              // dram.sv
  } txn_t;

  txn_t   rq [$];
  txn_t   wq [$];
  longint now;
  longint last_r [axi_id_t];             // latest due time per id, to keep same-id order
  longint last_b [axi_id_t];

  axi_r_t r;
  axi_b_t b;
  logic   ar_rdy, aw_rdy;                // room in the queues, as of the last edge

  // DRAM timing. The SoC's clock period in ps turns cycles into time.
  bit         use_dram = 1'b0;
  int         clk_ps = 7634;             // 131 MHz
  logic [9:0] tag;
  dram u_dram ();

  initial begin
    int ns;
    string kind, log_file;
    if ($test$plusargs("DRAM=")) begin
      use_dram = 1'b1;
      void'($value$plusargs("DRAM=%s", kind));
      if (!$value$plusargs("DRAM_NS=%d", ns)) ns = 40;
      if (!$value$plusargs("DRAM_LOG=%s", log_file)) log_file = "";
      void'($value$plusargs("CLK_PS=%d", clk_ps));
      u_dram.init(kind, ns, log_file);
    end
    if (LATENCY < 1) $fatal(1, "axi_mem: LATENCY must be at least 1");
  end

  // Called by the testbench to load a program or data
  function automatic void write_word(int unsigned addr, logic [31:0] data);
    write_beat(addr, axi_data_t'(data) << (32 * addr[5:2]), axi_strb_t'(4'hF) << (4 * addr[5:2]));
  endfunction

  // A whole 4 KiB page, beat 0 first (large images: much faster than words)
  function automatic void write_page(int unsigned addr, input axi_data_t data [64]);
    int first;
    new_page(addr);
    first = int'(pages[addr >> 12]) * 64;
    for (int i = 0; i < 64; i++) pool[first + i] = data[i];
  endfunction

  function automatic void new_page(int unsigned addr);
    if (!pages.exists(addr >> 12)) begin
      if (n_pages == PAGES) $fatal(1, "axi_mem: over %0d MB written (MEM_MB)", MEM_MB);
      for (int i = 0; i < 64; i++) pool[n_pages * 64 + i] = '0;
      pages[addr >> 12] = PW'(n_pages);
      n_pages++;
    end
  endfunction

  function automatic axi_data_t read_beat(int unsigned addr);
    if (addr >> 12 != rd_tag) begin
      if (!pages.exists(addr >> 12)) return '0;
      rd_tag = addr >> 12;
      rd_page = pages[rd_tag];
    end
    return pool[{rd_page, addr[11:6]}];
  endfunction

  function automatic void write_beat(int unsigned addr, axi_data_t data, axi_strb_t strb);
    axi_data_t m;
    new_page(addr);
    for (int j = 0; j < AXI_STRB_W; j++) m[8*j +: 8] = {8{strb[j]}};
    pool[{pages[addr >> 12], addr[11:6]}] = (pool[{pages[addr >> 12], addr[11:6]}] & ~m) | (data & m);
  endfunction

  function automatic void report();
    if (use_dram) u_dram.report(now * longint'(clk_ps));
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
      tag = '0;
      if (use_dram) u_dram.reset();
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
        t.tag = tag;
        if (use_dram) begin
          t.due = 0;
          u_dram.read(int'(tag), req.ar.addr, now * longint'(clk_ps));
          tag = tag + 1'b1;
        end else t.due = due_time(req.ar.id, last_r, 0);
        rq.push_back(t);
      end
      if (req.aw.valid && req.w.valid && aw_rdy) begin
        automatic txn_t t;
        if (req.aw.len != 0) $fatal(1, "axi_mem: bursts not supported yet");
        t.id = req.aw.id;  t.addr = req.aw.addr;  t.data = req.w.data;  t.strb = req.w.strb;
        t.tag = '0;
        if (use_dram) t.due = (u_dram.write(req.aw.addr, now * longint'(clk_ps)) + longint'(clk_ps) - 1) / longint'(clk_ps);
        else          t.due = due_time(req.aw.id, last_b, WR_DELAY);
        wq.push_back(t);
      end

      if (use_dram) u_dram.tick(now * longint'(clk_ps));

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
        automatic logic [(1 << AXI_ID_W)-1:0] older = '0;      // ids with an older read waiting
        r <= '0;
        foreach (rq[i]) begin
          if (use_dram ? !older[rq[i].id] && u_dram.done[rq[i].tag] >= 0 && u_dram.done[rq[i].tag] <= now * longint'(clk_ps)
                       : rq[i].due <= now) begin
            r <= '{valid: 1'b1, id: rq[i].id, data: read_beat(rq[i].addr), resp: 2'b00, last: 1'b1};
            rq.delete(i);
            break;
          end
          if (use_dram) older[rq[i].id] = 1'b1;
        end
      end

      ar_rdy <= rq.size() < QUEUE;
      aw_rdy <= wq.size() < QUEUE && (!use_dram || u_dram.wr_room());
      now = now + 1;
    end
  end

endmodule
