// soc_tb.sv
// System testbench: soc_top with tb/axi_mem.sv behind its AXI port. Loads a
// program at address 0, runs until the store to TOHOST, and writes the commit
// trace in the core's format (core/tb/tb_top.sv), for scripts/iss_soc.py.
//
// Plusargs
//   +HEX=<file>         program image, one 32-bit word per line (required)
//   +TRACE=<file>       write the commit trace here (leave out for long runs)
//   +MAX_CYCLES=<n>     give up after n cycles (default 100000)
//   +SEED=<n>           seed for the memory's random latency (JITTER > 0)
//   +WAVE               dump waves to wave.vcd

module soc_tb
  import core_pkg::*;
  import soc_pkg::*;
#(
  parameter int MEM_LAT  = 30,
  parameter int JITTER   = 0,
  parameter int WR_DELAY = 0,
  parameter int PRED     = PRED_TAGE,
  parameter int IC_BYTES = ICACHE_BYTES,
  parameter int DC_BYTES = DCACHE_BYTES,
  parameter int MSHRS    = DCACHE_MSHRS,
  parameter int WIDTH    = 2
);

  logic          clk;
  logic          rst;
  logic          halt;
  word_t         exit_code;
  commit_trace_t [WIDTH-1:0] trace;
  cache_stats_t  ic_stats, dc_stats;
  axi_req_t      axi_req;
  axi_resp_t     axi_resp;

  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  soc_top #(.PRED(PRED), .IC_BYTES(IC_BYTES), .DC_BYTES(DC_BYTES), .MSHRS(MSHRS),
            .WIDTH(WIDTH)) dut (
    .clk        (clk),
    .rst        (rst),
    .m_axi_req  (axi_req),
    .m_axi_resp (axi_resp),
    .halt       (halt),
    .exit_code  (exit_code),
    .trace      (trace),
    .ic_stats   (ic_stats),
    .dc_stats   (dc_stats)
  );

  axi_mem #(.LATENCY(MEM_LAT), .JITTER(JITTER), .WR_DELAY(WR_DELAY)) u_mem (
    .clk  (clk),
    .rst  (rst),
    .req  (axi_req),
    .resp (axi_resp)
  );

  string  hex_file, trace_file;
  longint max_cycles, cycles, retired;
  int     trace_fd = 0;
  int     seed;
  bit     ended;           // the store to TOHOST has committed
  longint end_cycles;
  logic [31:0] image [RAM_BYTES / 4];

  initial begin
    rst = 1'b1;
    cycles = 0;  retired = 0;  ended = 1'b0;  end_cycles = 0;
    if (!$value$plusargs("HEX=%s", hex_file)) $fatal(1, "missing +HEX=<program.hex>");
    if (!$value$plusargs("MAX_CYCLES=%d", max_cycles)) max_cycles = 100000;
    if ($value$plusargs("SEED=%d", seed)) void'($urandom(seed));
    if ($value$plusargs("TRACE=%s", trace_file)) begin
      trace_fd = $fopen(trace_file, "w");
      if (trace_fd == 0) $fatal(1, "cannot open %s", trace_file);
    end
    if ($test$plusargs("WAVE")) begin
      $dumpfile("wave.vcd");
      $dumpvars(0, soc_tb);
    end

    foreach (image[i]) image[i] = '0;
    $readmemh(hex_file, image);
    repeat (2) @(posedge clk);       // after the memory's reset clears it
    foreach (image[i]) if (image[i] != 0) u_mem.write_word(4 * i, image[i]);
    repeat (3) @(posedge clk);
    rst <= 1'b0;
  end

  always @(posedge clk) begin
    if (!rst) begin
      cycles <= cycles + 1;

      // Trace, up to (not including) the store to TOHOST; slots in program order
      begin
        automatic bit     done_now = ended;
        automatic longint n = 0;
        for (int k = 0; k < WIDTH; k++) begin
          if (trace[k].valid && trace[k].mem_we && trace[k].mem_addr == TOHOST_ADDR) done_now = 1'b1;
          if (trace[k].valid && !done_now) begin
            n++;
            if (trace_fd != 0) begin
              $fwrite(trace_fd, "%08x %08x", trace[k].pc, trace[k].insn);
              if (trace[k].rd_we && trace[k].rd != 0)
                $fwrite(trace_fd, " x%0d=%08x", trace[k].rd, trace[k].rd_val);
              if (trace[k].mem_we)
                $fwrite(trace_fd, " mem[%08x]=%08x", trace[k].mem_addr, trace[k].mem_wdata);
              $fwrite(trace_fd, "\n");
            end
          end
        end
        retired <= retired + n;
        if (done_now && !ended) begin
          ended      <= 1'b1;
          end_cycles <= cycles;
        end
      end

      if (halt) begin
        if (trace_fd != 0) $fclose(trace_fd);
        $display("cycles=%0d retired=%0d IPC=%0.3f flushes=%0d (memory latency %0d, jitter %0d, write delay %0d)",
                 end_cycles, retired, end_cycles == 0 ? 0.0 : real'(retired) / real'(end_cycles),
                 dut.u_core.perf.flushes, MEM_LAT, JITTER, WR_DELAY);
        $display("  I-cache: %0d accesses, %0d misses; D-cache: %0d accesses, %0d misses, %0d writebacks",
                 ic_stats.accesses, ic_stats.misses, dc_stats.accesses, dc_stats.misses, dc_stats.writebacks);
        if (exit_code == 0) begin
          $display("PASS");
          $finish;
        end else begin
          $fatal(1, "FAIL: exit code %0d", exit_code);
        end
      end

      if (cycles >= max_cycles) begin
        if (trace_fd != 0) $fclose(trace_fd);
        $fatal(1, "TIMEOUT after %0d cycles (%0d instructions retired)", cycles, retired);
      end
    end
  end

endmodule
