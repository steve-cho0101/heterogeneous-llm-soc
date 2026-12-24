// dram_tb.sv
// Traffic straight into dram.sv, no SoC (make dram-test). Prints bandwidth and
// latency per pattern; +DRAM_LOG= records the commands for scripts/dram_check.py.

module dram_tb;

  dram u ();

  localparam longint CLK = 1000;         // 1 ns: requests come faster than any channel serves
  string  kind, log_file;
  longint now = 0;
  int     tag = 0;

  // n requests, at most `depth` reads in flight. pattern 0: sequential; 1: random;
  // 2: the same bank, a new row each time. wr_pct: writes in percent. gap: cycles between requests
  task automatic run(string what, int n, int depth, int pattern, int wr_pct, int gap);
    int     q [$], sent = 0;
    longint start = now, lat = 0, sent_at [1024];
    int     reads = 0, wait_n = 0;
    int unsigned a;
    logic   we;
    while (sent < n || q.size() > 0 || u.wr.size() > 0) begin
      if (sent < n && wait_n == 0 && q.size() < depth && u.wr_room()) begin
        case (pattern)
          0:       a = 32'h4000_0000 + 32'(sent) * 64;
          1:       a = $urandom & 32'h0FFF_FFC0;
          default: a = 32'(sent) << 20;
        endcase
        we = int'($urandom_range(99, 0)) < wr_pct;
        if (we) void'(u.write(a, now));
        else begin
          u.read(tag, a, now);
          sent_at[tag] = now;
          q.push_back(tag);
          tag = (tag + 1) % 1024;
        end
        sent++;
        wait_n = gap;
      end else if (wait_n > 0) wait_n--;
      u.tick(now);
      for (int i = q.size() - 1; i >= 0; i--)
        if (u.done[q[i]] >= 0 && u.done[q[i]] <= now) begin
          lat += u.done[q[i]] - sent_at[q[i]];
          reads++;
          q.delete(i);
        end
      now += CLK;
    end
    now += 200 * CLK;                    // (its own bandwidth leaves this out)
    $display("%-34s %6.2f GB/s   read latency %7.1f ns", what,
             64.0 * real'(n) * 1000.0 / real'(now - 200 * CLK - start), reads > 0 ? real'(lat) / 1000.0 / real'(reads) : 0.0);
  endtask

  initial begin
    if (!$value$plusargs("DRAM=%s", kind)) kind = "ddr4";
    if (!$value$plusargs("DRAM_LOG=%s", log_file)) log_file = "";
    u.init(kind, 40, log_file);
    u.reset();
    run("one read at a time, random", 2000, 1, 1, 0, 100);
    run("one read at a time, new row", 2000, 1, 2, 0, 100);
    run("sequential reads", 60000, 64, 0, 0, 0);
    run("random reads", 20000, 64, 1, 0, 0);
    run("new row of one bank each time", 5000, 64, 2, 0, 0);
    run("sequential, 30% writes", 40000, 64, 0, 30, 0);
    run("random, 30% writes", 20000, 64, 1, 30, 0);
    run("random writes", 20000, 64, 1, 100, 0);
    run("random, 50% writes, light load", 20000, 8, 1, 50, 20);
    u.report(now);
    $finish;
  end

endmodule
