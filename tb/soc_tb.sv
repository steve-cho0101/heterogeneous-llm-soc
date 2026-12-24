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
//   +IMAGE=<file>       binary loaded at IMAGE_BASE (the model image, ref/export.py)
//   +CONSOLE=<file>     console bytes (MMIO CONSOLE) go here (default: stdout)
//   +WAVE               dump waves to wave.vcd
//   +CHAT               on MARK -2, read the next message from stdin into the model
//                       image (make chat): "<n_prompt> <steps> <at> <tokens at..n_prompt-1>"
//
// A store to the MMIO MARK register prints "MARK <value> <cycle> <counters>"
// (unit busy, idle and NPU read beats so far); the end prints VPU busy
// cycles by opcode and phase ("VPROF").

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
  parameter int WIDTH    = 2,
  parameter int MMIO_LAT = 2,
  parameter int MEM_QUEUE = 64,
  parameter int MEM_MB   = 64
);

  logic          clk;
  logic          rst;
  logic          halt;
  word_t         exit_code;
  commit_trace_t [WIDTH-1:0] trace;
  cache_stats_t  ic_stats, dc_stats;
  axi_req_t      axi_req;
  axi_resp_t     axi_resp;
  logic          console_valid, mark_valid;
  logic [7:0]    console_byte;
  logic [31:0]   mark_value;

  initial begin
    clk = 1'b0;
    forever #5 clk = ~clk;
  end

  soc_top #(.PRED(PRED), .IC_BYTES(IC_BYTES), .DC_BYTES(DC_BYTES), .MSHRS(MSHRS),
            .WIDTH(WIDTH), .MMIO_LAT(MMIO_LAT)) dut (
    .clk        (clk),
    .rst        (rst),
    .m_axi_req  (axi_req),
    .m_axi_resp (axi_resp),
    .halt       (halt),
    .exit_code  (exit_code),
    .trace      (trace),
    .ic_stats   (ic_stats),
    .dc_stats   (dc_stats),
    .console_valid (console_valid),
    .console_byte  (console_byte),
    .mark_valid    (mark_valid),
    .mark_value    (mark_value)
  );

  axi_mem #(.LATENCY(MEM_LAT), .JITTER(JITTER), .WR_DELAY(WR_DELAY), .QUEUE(MEM_QUEUE), .MEM_MB(MEM_MB)) u_mem (
    .clk  (clk),
    .rst  (rst),
    .req  (axi_req),
    .resp (axi_resp)
  );

  string  hex_file, trace_file;
  longint max_cycles, cycles, retired;
  int     trace_fd = 0;
  int     seed;
  longint npu_busy, vpu_busy;   // cycles each unit had a command
  longint both_busy, idle;      // cycles both had one; neither had one
  longint npu_beats;            // read beats the NPU took
  longint vpu_prof [16][32];    // VPU busy cycles by opcode and phase
  bit     ended;           // the store to TOHOST has committed
  longint end_cycles;
  logic [31:0] image [RAM_BYTES / 4];
  string  image_file, console_file;
  int     console_fd = 0;

  localparam logic [31:0] IMAGE_BASE   = 32'h4000_0000;

  // A 4 KiB page at a time; the rest of the last page is 0
  axi_data_t page [64];

  task automatic load_image(string file);
    int fd, got, n;
    fd = $fopen(file, "rb");
    if (fd == 0) $fatal(1, "cannot open %s", file);
    n = 0;
    do begin
      foreach (page[i]) page[i] = '0;
      got = $fread(page, fd);
      foreach (page[i]) page[i] = {<<8{page[i]}};      // $fread puts the first byte on top
      if (got > 0) u_mem.write_page(IMAGE_BASE + 32'(n), page);
      n += got;
    end while (got == 4096);
    $fclose(fd);
    $display("loaded %s: %0d bytes at %h", file, n, IMAGE_BASE);
  endtask

  // The host's side of make chat (sw/llm/llm.h, header words 7, 8, 9, 36). The
  // simulation stands still until the line is there. End of file ends the chat.
  int chat_fd = 0;
  int turns = 0;

  task automatic next_turn();
    int n, steps, at, tok, prompt;
    prompt = int'(32'(u_mem.read_beat(IMAGE_BASE) >> (32 * 9)));
    if ($fscanf(chat_fd, "%d %d %d", n, steps, at) != 3) n = 0;
    for (int i = at; i < n; i++) begin
      if ($fscanf(chat_fd, "%d", tok) != 1) $fatal(1, "chat: %0d tokens expected", n - at);
      u_mem.write_word(IMAGE_BASE + 32'(prompt + 4 * i), 32'(tok));
    end
    turns++;
    u_mem.write_word(IMAGE_BASE + 4 * 7, 32'(n));
    u_mem.write_word(IMAGE_BASE + 4 * 8, 32'(steps));
    u_mem.write_word(IMAGE_BASE + 4 * 36, 32'(turns));
  endtask

  initial begin
    rst = 1'b1;
    cycles = 0;  retired = 0;  ended = 1'b0;  end_cycles = 0;  npu_busy = 0;  vpu_busy = 0;
    both_busy = 0;  idle = 0;  npu_beats = 0;
    foreach (vpu_prof[i, j]) vpu_prof[i][j] = 0;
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
    if ($value$plusargs("IMAGE=%s", image_file)) load_image(image_file);
    if ($value$plusargs("CONSOLE=%s", console_file)) begin
      console_fd = $fopen(console_file, "w");
      if (console_fd == 0) $fatal(1, "cannot open %s", console_file);
    end
    if ($test$plusargs("CHAT")) begin
      chat_fd = $fopen("/dev/stdin", "r");
      if (chat_fd == 0) $fatal(1, "cannot open stdin");
    end
    repeat (3) @(posedge clk);
    rst <= 1'b0;
  end

  always @(posedge clk) begin
    if (!rst && console_valid) begin
      if (console_fd != 0) $fwrite(console_fd, "%c", console_byte);
      else                 $write("%c", console_byte);
    end
    if (!rst && mark_valid)
      $display("MARK %0d %0d npu_busy=%0d vpu_busy=%0d both_busy=%0d idle=%0d npu_beats=%0d",
               $signed(mark_value), cycles, npu_busy, vpu_busy, both_busy, idle, npu_beats);
    if (!rst && mark_valid && mark_value == 32'hFFFF_FFFE && chat_fd != 0) next_turn();
    if (!rst && dut.u_npu.busy) npu_busy <= npu_busy + 1;
    if (!rst && dut.u_vpu.busy) vpu_busy <= vpu_busy + 1;
    if (!rst && dut.u_npu.busy && dut.u_vpu.busy) both_busy <= both_busy + 1;
    if (!rst && !dut.u_npu.busy && !dut.u_vpu.busy) idle <= idle + 1;
    if (!rst && dut.u_vpu.busy) vpu_prof[dut.u_vpu.op][dut.u_vpu.ph] <= vpu_prof[dut.u_vpu.op][dut.u_vpu.ph] + 1;
    if (!rst && dut.u_npu.axi_resp.r.valid && dut.u_npu.axi_req.r_ready) npu_beats <= npu_beats + 1;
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
        if (console_fd != 0) $fclose(console_fd);
        $display("cycles=%0d retired=%0d IPC=%0.3f flushes=%0d (memory latency %0d, jitter %0d, write delay %0d)",
                 end_cycles, retired, end_cycles == 0 ? 0.0 : real'(retired) / real'(end_cycles),
                 dut.u_core.perf.flushes, MEM_LAT, JITTER, WR_DELAY);
        $display("  I-cache: %0d accesses, %0d misses; D-cache: %0d accesses, %0d misses, %0d writebacks",
                 ic_stats.accesses, ic_stats.misses, dc_stats.accesses, dc_stats.misses, dc_stats.writebacks);
        u_mem.report();
        foreach (vpu_prof[i, j]) if (vpu_prof[i][j] != 0) $display("VPROF %0d %0d %0d", i, j, vpu_prof[i][j]);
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
