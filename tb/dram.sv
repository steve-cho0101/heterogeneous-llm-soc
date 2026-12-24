// dram.sv
// Timing of one DRAM channel and its controller, for axi_mem with +DRAM=<kind>:
//   ddr4     DDR4-2400, 64 bits: 19.2 GB/s (8 KiB rows, 4 bank groups)
//   ddr4x32, ddr4x16: 32 and 16 bits, 2 and 4 bursts per 64 bytes: 9.6 and 4.8 GB/s
//   ddr5     DDR5-4400, one 32-bit half of a module: 17.6 GB/s (4 KiB rows, 8 groups)
// Behavioral, per transaction (as gem5's controller), times in ps.
//
//   - 1 rank, 4 banks per group; rows stay open until another one is needed
//   - checks tRCD, tRP, tCL, tRAS, tRC, tRRD, tFAW, tCCD, tRTP, tWR, tWTR, tRTW,
//     and refreshes every tREFI (all banks, tRFC)
//   - picks the request that can start first; on a tie row hits, then the oldest;
//     one waiting over 1 us (times the bursts per 64 bytes) goes first
//   - writes are answered on arrival and drained in groups; reads of a waiting
//     write are answered from the queue
//   - not modeled: command bus conflicts, power-down, read/write leveling
//   - addresses, low bits first: 64-byte beat, bank group, column, bank, row

module dram;

  // DDR4-2400 (17-17-17, x8 devices), changed by init for DDR5. The values are
  // those of gem5's DRAMInterface.py (DDR4_2400_8x8, DDR5_4400_4x8); tWTR counts from the
  // end of the data.
  longint tBURST = 3332, tCCD_L = 5000, tRCD = 14160, tCL = 14160, tCWL = 10000, tRP = 14160,
          tRAS = 32000, tRRD_S = 3332, tRRD_L = 4900, tFAW = 21000, tRTP = 7500, tWR = 15000,
          tWTR_S = 2500, tWTR_L = 7500, tRTW = 1666, tRFC = 350000, tREFI = 7800000;
  int     n_grp = 4, row_bits = 13;      // bank groups (4 banks each); log2(bytes per row)
  localparam int     WR_QUEUE = 64, WR_HIGH = 54, WR_LOW = 32, WR_MIN = 16;

  typedef struct {
    int          tag;
    int unsigned addr;
    longint      at;          // when it reaches the scheduler
  } req_t;

  typedef struct {
    logic   hit, pre;         // row open; another row must be closed first
    longint t_pre, t_act, t_cas, t_data;
  } plan_t;

  string  name;
  longint ctl = 40000;        // controller, PHY and clock crossing, both ways together
  longint burst = tBURST;     // data bus time of 64 bytes
  longint old = 1000000;      // a request waiting longer goes first
  int     log_fd = 0;

  req_t   rd [$], wr [$];
  longint done [1024];        // by tag: when the data is back; -1 while waiting

  // Banks {bank, group}, groups, and the whole channel
  logic   is_open [32];
  int     row [32];
  longint act_ok [32], pre_ok [32], cas_ok [32];
  longint grp_cas [8], grp_wtr [8], grp_act [8];
  longint any_wtr, last_act, bus_free, next_ref;
  longint faw [4];            // the last four activates, oldest first
  logic   bus_wr;             // direction of the last burst
  logic   draining;
  int     drained;

  longint n_rd, n_wr, n_hit, n_ref, n_fwd, lat_sum, busy;

  function automatic longint max2(longint a, longint b);
    return a > b ? a : b;
  endfunction

  function automatic int bank_of(int unsigned a);
    return (int'(a >> row_bits) / n_grp % 4) * n_grp + int'(a >> 6) % n_grp;
  endfunction

  function automatic int row_of(int unsigned a);
    return int'(a >> row_bits) / (4 * n_grp);
  endfunction

  function automatic void init(string kind, int ctl_ns, string log_file);
    int bursts = 1;
    name = kind;
    case (kind)
      "ddr4": ;
      "ddr4x32": begin bursts = 2; row_bits = 12; end
      "ddr4x16": begin bursts = 4; row_bits = 11; end
      "ddr5": begin
        tBURST = 3632;  tRCD = 14545;  tCL = 14545;  tCWL = 13637;  tRP = 14545;  tRRD_S = 3632;  tRRD_L = 5000;
        tFAW = 14545;   tWR = 30000;   tWTR_L = 10000;  tRTW = 2497;  tRFC = 295000;  tREFI = 3900000;
        n_grp = 8;      row_bits = 12;
      end
      default: $fatal(1, "+DRAM=<ddr4, ddr4x32, ddr4x16 or ddr5>, not %s", kind);
    endcase
    burst = tBURST * longint'(bursts);
    old = 1000000 * longint'(bursts);
    ctl = longint'(ctl_ns) * 1000;
    if (log_file != "") log_fd = $fopen(log_file, "w");
  endfunction

  function automatic void reset();
    rd.delete();
    wr.delete();
    for (int i = 0; i < 32; i++) begin
      is_open[i] = 1'b0;  row[i] = 0;  act_ok[i] = 0;  pre_ok[i] = 0;  cas_ok[i] = 0;
    end
    for (int i = 0; i < 8; i++) begin
      grp_cas[i] = 0;  grp_wtr[i] = 0;  grp_act[i] = 0;
    end
    for (int i = 0; i < 4; i++) faw[i] = -tFAW;
    any_wtr = 0;  last_act = -tRRD_S;  bus_free = 0;  next_ref = tREFI;  bus_wr = 1'b0;
    draining = 1'b0;  drained = 0;
    n_rd = 0;  n_wr = 0;  n_hit = 0;  n_ref = 0;  n_fwd = 0;  lat_sum = 0;  busy = 0;
  endfunction

  function automatic logic wr_room();
    return wr.size() < WR_QUEUE - 1;
  endfunction

  function automatic void read(int tag, int unsigned addr, longint now);
    foreach (wr[i]) if (wr[i].addr >> 6 == addr >> 6) begin
      done[tag] = now + ctl;
      n_fwd++;
      return;
    end
    done[tag] = -1;
    rd.push_back('{tag: tag, addr: addr, at: now + ctl / 2});
  endfunction

  // Returns when the write is acknowledged
  function automatic longint write(int unsigned addr, longint now);
    foreach (wr[i]) if (wr[i].addr >> 6 == addr >> 6) return now + ctl / 2;
    wr.push_back('{tag: 0, addr: addr, at: now + ctl / 2});
    return now + ctl / 2;
  endfunction

  // The earliest commands for a request
  function automatic plan_t plan(int unsigned addr, logic we, longint now);
    plan_t p;
    int b = bank_of(addr), g = b % n_grp;
    longint c;
    p.hit = is_open[b] && row[b] == row_of(addr);
    p.pre = is_open[b] && !p.hit;
    p.t_pre = max2(now, pre_ok[b]);
    p.t_act = 0;
    if (p.hit) c = max2(now, cas_ok[b]);
    else begin
      p.t_act = max2(p.pre ? p.t_pre + tRP : now, act_ok[b]);
      p.t_act = max2(p.t_act, max2(last_act + tRRD_S, grp_act[g] + tRRD_L));
      p.t_act = max2(p.t_act, faw[0] + tFAW);
      c = p.t_act + tRCD;
    end
    c = max2(c, grp_cas[g] + tCCD_L);
    if (!we) c = max2(c, max2(any_wtr, grp_wtr[g]));
    c = max2(c, bus_free + (we && !bus_wr ? tRTW : 0) - (we ? tCWL : tCL));
    p.t_cas = c;
    p.t_data = c + (we ? tCWL : tCL);
    return p;
  endfunction

  function automatic void issue(req_t q, logic we, plan_t p);
    int b = bank_of(q.addr), g = b % n_grp;
    longint fin = p.t_data + burst, last_cas = p.t_cas + burst - tBURST;
    if (!p.hit) begin
      if (log_fd != 0) begin
        if (p.pre) $fwrite(log_fd, "P %0d %0d\n", p.t_pre, b);
        $fwrite(log_fd, "A %0d %0d %0d\n", p.t_act, b, row_of(q.addr));
      end
      is_open[b] = 1'b1;
      row[b] = row_of(q.addr);
      act_ok[b] = p.t_act + tRAS + tRP;
      pre_ok[b] = p.t_act + tRAS;
      cas_ok[b] = p.t_act + tRCD;
      last_act = p.t_act;
      grp_act[g] = p.t_act;
      for (int i = 0; i < 3; i++) faw[i] = faw[i + 1];
      faw[3] = p.t_act;
    end else n_hit++;
    if (log_fd != 0) $fwrite(log_fd, "%s %0d %0d %0d %0d %0d\n", we ? "W" : "R", p.t_cas, b, row_of(q.addr), p.t_data, fin);
    grp_cas[g] = last_cas;
    pre_ok[b] = max2(pre_ok[b], we ? fin + tWR : last_cas + tRTP);
    if (we) begin
      grp_wtr[g] = fin + tWTR_L;
      any_wtr = fin + tWTR_S;
      n_wr++;
    end else begin
      done[q.tag] = fin + ctl / 2;
      lat_sum += done[q.tag] - (q.at - ctl / 2);
      n_rd++;
    end
    bus_free = fin;
    bus_wr = we;
    busy += burst;
  endfunction

  function automatic void refresh(longint now);
    longint t = now, r = 0;
    for (int i = 0; i < 32; i++) if (is_open[i]) t = max2(t, pre_ok[i]);
    for (int i = 0; i < 32; i++) begin
      if (is_open[i]) begin
        r = t + tRP;
        if (log_fd != 0) $fwrite(log_fd, "P %0d %0d\n", t, i);
      end
    end
    r = max2(r, t);
    for (int i = 0; i < 32; i++) if (!is_open[i]) r = max2(r, act_ok[i]);
    for (int i = 0; i < 32; i++) begin
      is_open[i] = 1'b0;
      act_ok[i] = r + tRFC;
    end
    if (log_fd != 0) $fwrite(log_fd, "F %0d\n", r);
    next_ref += tREFI;
    n_ref++;
  endfunction

  // Every SoC cycle: schedule until the data bus is booked far enough ahead
  // to hide a row change
  function automatic void tick(longint now);
    while (1) begin
      automatic logic   we, forced = 1'b0;
      automatic int     best = -1;
      automatic plan_t  p, bp;
      automatic logic   rd_there = rd.size() > 0 && rd[0].at <= now;
      automatic logic   wr_there = wr.size() > 0 && wr[0].at <= now;
      if (now >= next_ref) begin
        refresh(now);
        continue;
      end
      if (bus_free - now > tRP + tRCD + tCL) break;
      if (draining) begin
        if (!wr_there || (rd_there && drained >= WR_MIN && wr.size() < WR_LOW)) draining = 1'b0;
      end
      if (!draining && wr_there && (!rd_there || wr.size() >= WR_HIGH)) begin
        draining = 1'b1;
        drained = 0;
      end
      we = draining;
      if (!we && !rd_there) break;
      if (we) begin
        foreach (wr[i]) if (wr[i].at <= now && !forced) begin
          p = plan(wr[i].addr, 1'b1, now);
          if (best < 0 || p.t_cas < bp.t_cas || (p.t_cas == bp.t_cas && p.hit && !bp.hit)) begin
            best = i;  bp = p;
          end
          forced = i == 0 && now - wr[i].at > old;
        end
        issue(wr[best], 1'b1, bp);
        wr.delete(best);
        drained++;
      end else begin
        foreach (rd[i]) if (rd[i].at <= now && !forced) begin
          p = plan(rd[i].addr, 1'b0, now);
          if (best < 0 || p.t_cas < bp.t_cas || (p.t_cas == bp.t_cas && p.hit && !bp.hit)) begin
            best = i;  bp = p;
          end
          forced = i == 0 && now - rd[i].at > old;
        end
        issue(rd[best], 1'b0, bp);
        rd.delete(best);
      end
    end
  endfunction

  function automatic void report(longint now);
    $display("DRAM: %s, %0d reads, %0d writes, %0d from the write queue, row hits %0.1f%%, %0d refreshes, bus busy %0.1f%%, read latency %0.1f ns",
             name, n_rd, n_wr, n_fwd, 100.0 * real'(n_hit) / real'(max2(n_rd + n_wr, 1)), n_ref,
             100.0 * real'(busy) / real'(max2(now, 1)), real'(lat_sum) / 1000.0 / real'(max2(n_rd, 1)));
    if (log_fd != 0) $fclose(log_fd);
  endfunction

endmodule
