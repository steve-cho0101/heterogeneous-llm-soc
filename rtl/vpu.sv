// vpu.sv
// The VPU: element-wise fixed-point operations on vectors in memory, bit for
// bit as ref/fixed_ops.py (and sw/llm/ops.c). Front: cmd_queue (unit 2).
//
// Each command loads its operands into local buffers (DMA; any alignment),
// runs one or more passes over them, 16 int32 lanes per cycle, with a
// sequential scalar unit (64-bit divide, square root) for the one value per
// vector or group that needs it, then writes the result.
//
// Buffers are SRAMs of 64-byte rows (rtl/sram.sv: one read port, one write
// port, data the cycle after the read):
//   - loads: each beat is rotated by the stream's alignment against the one
//     before it and written as one row
//   - passes: one row (16 lanes) read per cycle, computed the next
//   - LUT passes (softmax exp, SiLU): LUT_PORTS lookups per cycle; C has one
//     copy per port, each in two banks (even and odd rows), so words idx and
//     idx + 1 come from one read of each bank
//   - quantize writes byte i of O; its store realigns by the group's start
//
// Commands (words after header and wait count):
//   1 DEQUANT  q, n, m, e, y              y[i] = sat32(rs(q[i] * m, e - 16)), q int8
//   2 RMSNORM  x, w, n, y, eps
//   3 QUANTIZE x, n, group, q, q_es, q_gs, sm, se, s_gs, inv127_m, inv127_e
//              int8 q[g * q_gs + i * q_es], scale pair (sm, se)[g * s_gs bytes]
//   4 ROPE     x, cos, sin, n, hs, y      cos/sin: the position's row (hs/2 words)
//   5 SOFTMAX  x, n, y, lut, log2e, exp2_bits
//   6 MULSC    x, m, e, n, out_frac, y    one scale pair per element
//   7 SILU_MUL a, b, n, y, lut, sig_range, sig_step_bits
//   8 ADD      a, b, n, y                 saturating
//   9 ARGMAX   x, n, y                    y: the index of the first largest (one word)
// Limits: n <= MAX_N (ARGMAX: any n); vector outputs y 64-byte aligned;
// QUANTIZE with q_es = 1: q and q_gs multiples of 64; ROPE: hs a multiple
// of 16; LUTs fit a buffer. Bad commands set STATUS bit 0 and still complete.

module vpu
  import soc_pkg::*;
#(
  parameter int MAX_N     = 1024,       // elements per vector (int32); a multiple of 32
  parameter int RD_DEPTH  = 64,         // reads in flight
  parameter int LUT_PORTS = 4           // LUT lookups per cycle: 1, 2 or 4
)(
  input  logic        clk,
  input  logic        rst,

  input  reg_req_t    reg_req,
  output reg_resp_t   reg_resp,
  input  logic [31:0] done_all [UNITS],
  output logic [31:0] done_count,

  output axi_req_t    axi_req,
  input  axi_resp_t   axi_resp
);

  localparam int L     = 16;                       // lanes
  localparam int NBUF  = 4 * MAX_N + 128;          // bytes per buffer: a vector, or the 1025-word LUT
  localparam int NR    = NBUF / 64;                // rows per buffer
  localparam int RW    = $clog2(NR);
  localparam int NRH   = (NR + 1) / 2;             // rows per C bank
  localparam int CW    = $clog2(NRH);
  localparam int LP    = LUT_PORTS;
  localparam int LG    = L / LP;                   // LUT passes: lane groups per row
  localparam int GW    = $clog2(LG);
  localparam int RDW   = $clog2(RD_DEPTH);
  localparam int WFD   = 8;                        // write FIFO entries

  typedef enum logic [3:0] {
    OP_DEQUANT = 1, OP_RMSNORM = 2, OP_QUANTIZE = 3, OP_ROPE = 4, OP_SOFTMAX = 5,
    OP_MULSC = 6, OP_SILU = 7, OP_ADD = 8, OP_ARGMAX = 9
  } op_t;

  // ---- Command ---------------------------------------------------------------
  logic        cmd_valid, cmd_ready, done;
  logic [31:0] cmd [CMD_MAX_WORDS];
  logic [7:0]  error;

  cmd_queue u_q (
    .clk        (clk),
    .rst        (rst),
    .reg_req    (reg_req),
    .reg_resp   (reg_resp),
    .done_all   (done_all),
    .done_count (done_count),
    .cmd_valid  (cmd_valid),
    .cmd        (cmd),
    .cmd_ready  (cmd_ready),
    .done       (done),
    .error      (error)
  );

  op_t         op;
  logic [31:0] a [11];                  // the command's arguments
  wire  [31:0] n = op == OP_DEQUANT ? a[1] : op == OP_RMSNORM ? a[2] :
                   op == OP_ROPE ? a[3] : op == OP_MULSC ? a[3] :
                   op == OP_SILU || op == OP_ADD ? a[2] : a[1];

  // Check a command before it starts
  function automatic logic cmd_ok(logic [31:0] c [CMD_MAX_WORDS]);
    case (c[0][7:4] == 0 ? c[0][3:0] : 4'd0)
      OP_DEQUANT:  return c[3] != 0 && c[3] <= MAX_N && c[6][5:0] == 0;
      OP_RMSNORM:  return c[4] != 0 && c[4] <= MAX_N && c[5][5:0] == 0;
      OP_QUANTIZE: return c[3] != 0 && c[3] <= MAX_N && c[4] != 0 && c[4] <= c[3] &&
                          (c[6] != 1 || c[5][5:0] == 0 && c[7][5:0] == 0) &&
                          c[8][1:0] == 0 && c[9][1:0] == 0 && c[10][1:0] == 0;
      OP_ROPE:     return c[5] != 0 && c[5] <= MAX_N && c[5][0] == 0 && c[6] != 0 && c[6][3:0] == 0 &&
                          c[6] <= 2 * MAX_N && c[7][5:0] == 0;
      OP_SOFTMAX:  return c[3] != 0 && c[3] <= MAX_N && c[4][5:0] == 0 && c[7] >= 1 && c[7] <= 16 &&
                          (32'd1 << c[7]) + 1 <= NBUF / 4;
      OP_MULSC:    return c[5] != 0 && c[5] <= MAX_N && c[7][5:0] == 0;
      OP_SILU:     return c[4] != 0 && c[4] <= MAX_N && c[5][5:0] == 0 && c[8] <= 16 &&
                          ((2 * c[7]) << c[8]) + 1 <= NBUF / 4;
      OP_ADD:      return c[4] != 0 && c[4] <= MAX_N && c[5][5:0] == 0;
      OP_ARGMAX:   return c[3] != 0 && c[4][1:0] == 0;
      default:     return 1'b0;
    endcase
  endfunction

  wire ok = cmd_ok(cmd);
  assign error = (cmd_valid && cmd_ready && !ok) ? 8'h01 : 8'h00;

  // ---- Fixed-point helpers (as sw/llm/ops.c) -------------------------------------
  function automatic logic signed [63:0] rs(logic signed [63:0] v, int s);
    return (v + (64'sd1 <<< (s - 1))) >>> s;
  endfunction

  function automatic logic signed [31:0] sat32(logic signed [63:0] v);
    if (v > 64'sd2147483647)  return 32'sh7FFF_FFFF;
    if (v < -64'sd2147483648) return 32'sh8000_0000;
    return v[31:0];
  endfunction

  function automatic logic signed [63:0] mul(logic signed [31:0] x, logic signed [31:0] y);
    return 64'(x) * 64'(y);
  endfunction

  function automatic int bitlen64(logic [63:0] v);
    for (int i = 63; i >= 0; i--) if (v[i]) return i + 1;
    return 0;
  endfunction

  typedef struct packed { logic signed [31:0] m, e; } pair_t;

  function automatic pair_t pair_mul(logic signed [31:0] am, logic signed [31:0] ae,
                                     logic signed [31:0] bm, logic signed [31:0] be);
    pair_t r;
    logic signed [63:0] p, q;
    if (am == 0 || bm == 0) return '{m: 0, e: 31};
    p = mul(am, bm);
    if (p >= 64'sd1 <<< 61) begin q = rs(p, 31); r.e = ae + be - 31; end
    else                    begin q = rs(p, 30); r.e = ae + be - 30; end
    if (q == 64'sd1 <<< 31) begin q = 64'sd1 <<< 30; r.e = r.e - 1; end
    r.m = q[31:0];
    return r;
  endfunction

  function automatic logic signed [32:0] sx(logic [31:0] v);   // a multiplier input
    return {v[31], v};
  endfunction

  // ---- LUT lookups (exp_neg, sigmoid_q30 in ops.c), split at the table read -------------
  // The products come from the lanes' multipliers.
  typedef struct packed { logic [31:0] idx, fr, nn; } lk_t;

  // y = rs(d * log2e, 30): its integer part and table position
  function automatic lk_t exp_idx(logic signed [63:0] d_log2e, int bits);
    logic signed [63:0] y;
    int sh;
    lk_t r;
    y     = rs(d_log2e, 30);
    sh    = 16 - bits;
    r.nn  = 32'(y >>> 16);
    r.idx = 32'(int'(y[15:0]) >> sh);
    r.fr  = 32'(int'(y[15:0]) & ((1 << sh) - 1));
    return r;
  endfunction

  // lo + rs((hi - lo) * fr, sh); LUTs are uint32
  function automatic logic signed [63:0] interp(logic [31:0] lo, logic signed [63:0] dfr, int sh);
    return $signed(64'(lo)) + rs(dfr, sh);
  endfunction

  function automatic logic signed [31:0] exp_fin(logic signed [63:0] v, logic [31:0] nn);
    logic signed [63:0] s;
    s = 64'sd14 - 64'($signed(nn));
    return s > 62 ? 32'sd0 : 32'(rs(v, int'(s)));
  endfunction

  function automatic lk_t sig_idx(logic signed [31:0] x, logic signed [31:0] range, int step_bits);
    logic signed [63:0] u, top;
    int sh;
    lk_t r;
    u   = 64'(x) + (64'(range) <<< 16);
    top = ((64'sd2 * 64'(range)) <<< 16) - 1;
    if (u < 0)   u = 0;
    if (u > top) u = top;
    sh    = 16 - step_bits;
    r.idx = 32'(u >>> sh);
    r.fr  = 32'(int'(u[31:0]) & ((1 << sh) - 1));
    r.nn  = '0;
    return r;
  endfunction

  // Words idx and idx + 1 of C from the rows read: row idx / 16 is in bank
  // (idx / 16) % 2, the next row in the other bank
  function automatic logic [63:0] lut_pair(logic [511:0] e_row, logic [511:0] o_row, logic [31:0] idx);
    logic [511:0] r0, r1;
    r0 = idx[4] ? o_row : e_row;
    r1 = idx[4] ? e_row : o_row;
    return {idx[3:0] == 4'hF ? r1[31:0] : r0[32 * (32'(idx[3:0]) + 1) +: 32], r0[32 * 32'(idx[3:0]) +: 32]};
  endfunction

  // ---- Phases --------------------------------------------------------------------------
  typedef enum logic [4:0] {
    PH_IDLE, PH_LOAD, PH_PASS, PH_DIV, PH_SQRT, PH_STORE, PH_STORE_Q, PH_STORE_S,
    PH_STORE_W, PH_ACK
  } phase_t;

  // Passes, in the order each op runs them
  typedef enum logic [3:0] {
    PS_DEQUANT, PS_SS, PS_NORM, PS_QMAX, PS_QOUT, PS_ROPE, PS_MAX, PS_EXP, PS_SCALE,
    PS_MULSC, PS_SILU, PS_ADD, PS_AMAX
  } pass_t;

  phase_t ph;
  pass_t  ps;
  logic   busy;
  logic [31:0] c, c_end;                // row of a pass (16 elements) to read next, last row
  logic [31:0] i_lo, i_hi;              // element range of a pass (inclusive)
  logic        iss_more;                // rows left to read
  logic        p1_v;                    // a row was read last cycle: compute it
  logic [31:0] p1_c;
  logic        p1_rh, p1_cp;            // its rope half row; its C row's bank
  logic [L-1:0] p1_m;                   // its lanes in i_lo..i_hi
  logic        p2_v, p3_v, p3_last;     // stage 2: finish and write; stage 3: NORM's write, the pass's end
  logic [31:0] p2_c, p3_c;
  logic [L-1:0] p2_m;
  logic signed [63:0] pr1_r [L], pr2_r [L];  // stage 1 -> 2: the products (ADD: the sum; MULSC: the shift)
  logic signed [71:0] ss_r;             // SS: the row's sum of squares
  logic [4:0]  lstep;                   // LUT passes: step within the row
  logic [GW-1:0] gi, g1, g2, g3;        // LUT passes: group in issue and finish stages 1, 2, 3
  logic        lf1_v, lf2_v, lf3_v;     // finish stages 1, 2, 3 valid
  logic [L-1:0] lmask;                  // LUT passes: the row's lanes below n
  logic        yw_v;                    // LUT passes: write yrow to row yw_c
  logic [31:0] yw_c;
  logic signed [31:0] yrow [L];         // LUT passes: results of the row
  lk_t         lq [LP];                 // LUT passes: lookups read last cycle
  logic [31:0]        f1_lo [LP];       // finish stage 1: LUT word idx, (hi - lo) * fr, exp's int part
  logic signed [63:0] f1_pr [LP];
  logic [31:0]        f1_nn [LP];
  logic signed [63:0] f2_r [LP];        // finish stage 2: exp result, or SiLU's x * sigmoid
  logic signed [63:0] es_r;             // finish stage 2: the group's exp sum
  wire  lut_ps = ps == PS_EXP || ps == PS_SILU;

  // Loads: up to 3 streams into A, B, C
  typedef struct packed { logic [1:0] dst; logic [31:0] addr, bytes; } stream_t;
  stream_t     st [3];
  logic [1:0]  n_st;                    // streams in this load
  logic [1:0]  is_st;                   // stream being issued
  logic [31:0] is_addr;                 // next beat to read
  logic [RDW:0] rd_out;
  typedef struct packed { logic [1:0] s; logic [31:0] beat; } tag_t;
  tag_t        tags [RD_DEPTH];
  logic [RDW-1:0] tag_h, tag_t_;
  logic [511:0]   ld_hold;              // the stream's previous beat
  logic           fl_v;                 // a stream's last row, written the cycle after its last beat
  logic [1:0]     fl_dst;
  logic [RW-1:0]  fl_row;
  logic [511:0]   fl_data;

  // Scalars
  logic signed [63:0] acc64;            // sum of squares / sum of exps
  logic signed [31:0] mx;               // max
  logic [63:0]        qm;               // quantize: max |x|
  logic signed [31:0] inv, recip;       // rmsnorm 1/rms, softmax 1/sum, quantize 127/max
  int                 k_sh;             // rmsnorm normalization shift
  (* fsm_encoding = "none" *)           // not a state machine (Yosys would extract 65 states)
  int                 qb;               // quantize: bit length of max
  logic [31:0]        grp;              // quantize: group number
  logic signed [31:0] best_v [L];
  logic [31:0]        best_i [L];
  logic               best_ok [L];
  logic [31:0]        chunk;            // argmax: chunk number (MAX_N elements each)
  logic [31:0]        rope_mod;         // (16 c) mod hs

  // Divider (u64 / u64, one bit per cycle) and square root (floor, as isqrt64)
  logic [63:0]  dv_n, dv_d, dv_q;
  logic [64:0]  dv_r;
  logic [6:0]   dv_i;
  logic [63:0]  sq_v, sq_r, sq_bit;
  logic [2:0]   div_what;               // which division this is
  localparam logic [2:0] D_SSN = 0, D_INV = 1, D_RECIP = 2, D_QUANT = 3;

  // Writes
  typedef struct packed { logic [31:0] addr; logic [63:0] strb; axi_data_t data; } wbeat_t;
  wbeat_t wf [WFD];
  logic [$clog2(WFD)-1:0] wf_h, wf_t;
  logic [$clog2(WFD):0]   wf_n;
  logic [31:0] n_aw, n_b;
  logic [31:0] st_i, st_end;            // stores: rows of O read, rows to read
  logic        s1_v;                    // a row of O was read last cycle: write it
  logic [31:0] s1_i;
  logic [511:0] s_hold;                 // quantize store: the previous row
  wire  wf_room = wf_n != ($clog2(WFD)+1)'(WFD);

  // ---- Buffers ---------------------------------------------------------------------
  logic          a_we, b_we, c_we, o_we;
  logic [RW-1:0] a_wa, b_wa, c_wa, o_wa;
  logic [511:0]  a_wd, b_wd, c_wd, o_wd;
  logic [63:0]   o_be;
  logic          a_re, b_re, o_re;
  logic [RW-1:0] a_ra, b_ra, o_ra;
  logic [511:0]  a_rd, b_rd, o_rd;
  logic          c_re  [LP];
  logic [CW-1:0] ce_ra [LP], co_ra [LP];
  logic [511:0]  ce_rd [LP], co_rd [LP];

  sram #(.W(512), .D(NR)) u_a (.clk(clk), .we(a_we), .wa(a_wa), .wd(a_wd), .be('1),
                               .re(a_re), .ra(a_ra), .rd(a_rd));
  sram #(.W(512), .D(NR)) u_b (.clk(clk), .we(b_we), .wa(b_wa), .wd(b_wd), .be('1),
                               .re(b_re), .ra(b_ra), .rd(b_rd));
  sram #(.W(512), .D(NR)) u_o (.clk(clk), .we(o_we), .wa(o_wa), .wd(o_wd), .be(o_be),
                               .re(o_re), .ra(o_ra), .rd(o_rd));
  for (genvar p = 0; p < LP; p++) begin : g_c
    sram #(.W(512), .D(NRH)) u_ce (.clk(clk), .we(c_we && !c_wa[0]), .wa(CW'(c_wa >> 1)),
                                   .wd(c_wd), .be('1), .re(c_re[p]), .ra(ce_ra[p]), .rd(ce_rd[p]));
    sram #(.W(512), .D(NRH)) u_co (.clk(clk), .we(c_we && c_wa[0]), .wa(CW'(c_wa >> 1)),
                                   .wd(c_wd), .be('1), .re(c_re[p]), .ra(co_ra[p]), .rd(co_rd[p]));
  end

  // ---- Load: issue ------------------------------------------------------------------
  wire  [31:0] st_end_b = st[is_st].addr + st[is_st].bytes - 1;
  wire  [31:0] st_last  = {st_end_b[31:6], 6'b0};
  wire  ld_issue = busy && ph == PH_LOAD && is_st < n_st && rd_out != (RDW+1)'(RD_DEPTH);

  always_comb begin
    axi_req = '0;
    axi_req.ar.valid = ld_issue;
    axi_req.ar.addr  = is_addr;
    axi_req.ar.size  = 3'd6;
    axi_req.aw.valid = wf_n != 0;
    axi_req.aw.addr  = wf[wf_h].addr;
    axi_req.aw.size  = 3'd6;
    axi_req.w.valid  = axi_req.aw.valid;
    axi_req.w.data   = wf[wf_h].data;
    axi_req.w.strb   = wf[wf_h].strb;
    axi_req.w.last   = 1'b1;
    axi_req.r_ready  = 1'b1;
    axi_req.b_ready  = 1'b1;
  end
  wire ar_fire = axi_req.ar.valid && axi_resp.ar_ready;
  wire r_fire  = axi_resp.r.valid;
  wire aw_fire = axi_req.aw.valid && axi_resp.aw_ready && axi_resp.w_ready;
  wire b_fire  = axi_resp.b.valid;

  assign cmd_ready = !busy;
  assign done = busy && ph == PH_ACK && wf_n == 0 && n_b == n_aw;

  // ---- Load: realign each beat into a row ---------------------------------------------
  // Row r of a stream (its bytes 64r..) = the tail of beat r and the head of
  // beat r + 1. Beat k > 0 completes row k - 1; the last beat may also start
  // one more row, written the next cycle (fl_*). The next stream goes to
  // another buffer, so the two writes never meet in one buffer.
  tag_t        rt;
  stream_t     rsm;
  logic [31:0] rk, r_end;
  logic        rlast;
  logic [511:0] ld_row, ld_tail;
  always_comb begin
    rt      = tags[tag_h];
    rsm     = st[rt.s];
    rk      = (rt.beat - {rsm.addr[31:6], 6'b0}) >> 6;
    r_end   = rsm.addr + rsm.bytes - 1;
    rlast   = rt.beat == {r_end[31:6], 6'b0};
    ld_row  = 512'({axi_resp.r.data, rk == 0 ? axi_resp.r.data : ld_hold} >> {rsm.addr[5:0], 3'b0});
    ld_tail = 512'({axi_resp.r.data, axi_resp.r.data} >> {rsm.addr[5:0], 3'b0});
  end
  wire          ld_w   = r_fire && (rk != 0 || rlast);
  wire [RW-1:0] ld_wa  = rk == 0 ? '0 : RW'(rk - 1);
  wire          fl_set = r_fire && rlast && rk != 0 && (rsm.bytes + 63) >> 6 == rk + 1;

  always_comb begin
    a_we = ld_w && rsm.dst == 2'd0 || fl_v && fl_dst == 2'd0;
    b_we = ld_w && rsm.dst == 2'd1 || fl_v && fl_dst == 2'd1;
    c_we = ld_w && rsm.dst == 2'd2 || fl_v && fl_dst == 2'd2;
    a_wa = ld_w && rsm.dst == 2'd0 ? ld_wa : fl_row;
    b_wa = ld_w && rsm.dst == 2'd1 ? ld_wa : fl_row;
    c_wa = ld_w && rsm.dst == 2'd2 ? ld_wa : fl_row;
    a_wd = ld_w && rsm.dst == 2'd0 ? ld_row : fl_data;
    b_wd = ld_w && rsm.dst == 2'd1 ? ld_row : fl_data;
    c_wd = ld_w && rsm.dst == 2'd2 ? ld_row : fl_data;
  end

  // ---- Next steps after a pass, division or store ---------------------------------------
  // Start a pass over elements lo..hi
  task automatic start_pass(pass_t p, logic [31:0] lo, logic [31:0] hi);
    ph    <= PH_PASS;
    ps    <= p;
    i_lo  <= lo;
    i_hi  <= hi;
    c     <= lo >> 4;
    c_end <= hi >> 4;
    iss_more <= 1'b1;
    lstep <= '0;
  endtask

  // num / den, one quotient bit per cycle. The quotient is known to be below
  // 2**qbits, so its higher bits are 0 and the remainder starts as num >> qbits.
  task automatic start_div(logic [2:0] what, logic [63:0] num, logic [63:0] den, logic [6:0] qbits);
    ph <= PH_DIV;
    div_what <= what;
    dv_n <= num;
    dv_d <= den;
    dv_q <= '0;
    dv_r <= qbits == 7'd64 ? '0 : 65'(num) >> qbits;
    dv_i <= qbits;
  endtask

  // Store `bytes` of O to the aligned address y
  task automatic start_store(logic [31:0] bytes);
    ph <= PH_STORE;
    st_i <= '0;
    st_end <= (bytes + 63) >> 6;
  endtask

  // Quantize: the group starting at element lo
  task automatic quant_group(logic [31:0] lo);
    automatic logic [31:0] hi = lo + a[2] - 1;
    if (hi >= a[1]) hi = a[1] - 1;
    qm <= 64'd1;
    start_pass(PS_QMAX, lo, hi);
  endtask

  // Argmax: load chunk k
  task automatic argmax_chunk(logic [31:0] k);
    automatic logic [31:0] left = a[1] - k * MAX_N;
    chunk <= k;
    st[0] <= '{dst: 2'd0, addr: a[0] + k * (4 * MAX_N), bytes: 4 * (left > MAX_N ? MAX_N : left)};
    n_st  <= 2'd1;
    is_st <= '0;
    is_addr <= {a[0][31:6], 6'b0} + k * (4 * MAX_N);
    ph <= PH_LOAD;
  endtask

  // ---- Reads: pass rows, LUT lookups, rows to store ----------------------------------------
  // NORM reads a row every other cycle (stage 2 reuses its product registers)
  wire iss       = busy && ph == PH_PASS && !lut_ps && iss_more && !(ps == PS_NORM && p1_v);
  wire lut_row   = busy && ph == PH_PASS && lut_ps && (lstep == 0 || lstep == 5'(LG + 3) && c != c_end);
  wire lut_issue = busy && ph == PH_PASS && lut_ps && lstep >= 1 && lstep <= 5'(LG);
  wire lut_f1    = lf1_v;
  wire lut_f2    = lf2_v;
  wire lut_f3    = lf3_v;
  wire s_iss     = busy && (ph == PH_STORE || ph == PH_STORE_Q) && st_i != st_end &&
                   32'(wf_n) + 32'(s1_v) < WFD;
  wire [31:0] rope_row = rope_mod >> 5;
  lk_t lk_now [LP];                     // LUT lookups of this cycle (datapath below)

  always_comb begin
    a_re = 1'b0;  a_ra = '0;
    b_re = 1'b0;  b_ra = '0;
    o_re = 1'b0;  o_ra = '0;
    for (int p = 0; p < LP; p++) begin
      c_re[p] = 1'b0;  ce_ra[p] = '0;  co_ra[p] = '0;
    end
    if (iss) begin
      a_re = ps != PS_SCALE;
      a_ra = ps == PS_DEQUANT ? RW'(c >> 2) : ps == PS_AMAX ? RW'(c - (i_lo >> 4)) : RW'(c);
      b_re = ps == PS_NORM || ps == PS_ROPE || ps == PS_MULSC || ps == PS_ADD;
      b_ra = ps == PS_ROPE ? RW'(rope_row) : RW'(c);
      c_re[0]  = ps == PS_ROPE || ps == PS_MULSC;
      ce_ra[0] = CW'((ps == PS_ROPE ? rope_row : c) >> 1);
      co_ra[0] = ce_ra[0];
      o_re = ps == PS_SCALE;
      o_ra = RW'(c);
    end
    if (lut_row) begin
      a_re = 1'b1;
      b_re = ps == PS_SILU;
      a_ra = RW'(lstep == 0 ? c : c + 1);
      b_ra = a_ra;
    end
    if (lut_issue)
      for (int p = 0; p < LP; p++) begin
        automatic logic [31:0] r1 = (lk_now[p].idx >> 4) + 1;
        c_re[p]  = 1'b1;
        co_ra[p] = CW'(lk_now[p].idx >> 5);
        ce_ra[p] = r1 >> 1 >= NRH ? '0 : CW'(r1 >> 1);
      end
    if (s_iss) begin
      o_re = 1'b1;
      o_ra = ph == PH_STORE ? RW'(st_i) :
             a[4] == 1      ? RW'((i_lo >> 6) + st_i) : RW'((i_lo + st_i) >> 6);
    end
  end

  // ---- Datapath: the row read last cycle, or a LUT pass's lane groups ------------------------
  // Two 33 x 33 multipliers per lane, shared by every op (one runs at a
  // time). A multiplier's inputs come from registers or buffer reads and
  // its product goes to a register: passes multiply in stage 1 and finish
  // in stage 2 (NORM's second product in stage 2, its write in stage 3).
  // LUT port p uses lane p (exp: d * log2e), p + LP (interpolation, then
  // SiLU's x * sigmoid) and p + 2 LP (SiLU's s * b), so LP <= 5.
  logic signed [31:0]  xa [L], xb [L], xc [L], xo [L];
  logic [511:0]        c_row;
  logic signed [32:0]  m1a [L], m1b [L], m2a [L], m2b [L];
  logic signed [63:0]  pr1 [L], pr2 [L];
  logic [63:0]         lw [LP];         // LUT words idx, idx + 1 of each port
  logic signed [127:0] ss;
  logic signed [63:0]  esum;
  logic signed [31:0]  ye [LP];         // LUT pass: exp results of finish stage 2
  logic signed [31:0]  yl [LP];         // LUT pass: finish stage 3's results

  always_comb begin
    c_row = p1_cp ? co_rd[0] : ce_rd[0];
    for (int l = 0; l < L; l++) begin
      xa[l] = a_rd[32 * l +: 32];
      xb[l] = b_rd[32 * l +: 32];
      xc[l] = c_row[32 * l +: 32];
      xo[l] = o_rd[32 * l +: 32];
      m1a[l] = '0;  m1b[l] = '0;  m2a[l] = '0;  m2b[l] = '0;
    end
    for (int p = 0; p < LP; p++) begin
      lw[p] = lut_pair(ce_rd[p], co_rd[p], lq[p].idx);
      lk_now[p] = '0;
      ye[p] = '0;
      yl[p] = '0;
    end

    // Slot 1
    if (p1_v)
      for (int l = 0; l < L; l++) begin
        automatic int b = 16 * int'(p1_c[1:0]) + l;
        automatic int h = l / 2;
        case (ps)
          PS_DEQUANT:        begin m1a[l] = 33'($signed(a_rd[8 * b +: 8])); m1b[l] = sx(a[2]); end
          PS_SS:             begin m1a[l] = sx(xa[l]); m1b[l] = sx(xa[l]); end
          PS_NORM, PS_QOUT:  begin m1a[l] = sx(xa[l]); m1b[l] = sx(inv); end
          PS_SCALE:          begin m1a[l] = sx(xo[l]); m1b[l] = sx(recip); end
          PS_MULSC:          begin m1a[l] = sx(xa[l]); m1b[l] = sx(xb[l]); end
          PS_ROPE: begin     // lane 2h: x0 * cos, lane 2h + 1: x0 * sin
            m1a[l] = sx(xa[2 * h]);
            m1b[l] = l % 2 == 0 ? sx(xb[8 * int'(p1_rh) + h]) : sx(xc[8 * int'(p1_rh) + h]);
          end
          default: ;
        endcase
      end
    if (lut_issue && ps == PS_EXP)
      for (int p = 0; p < LP; p++) begin
        automatic logic signed [63:0] d = 64'(xa[int'(gi) * LP + p]) - 64'(mx);
        m1a[p] = sx(d < -64'sd2147483648 ? 32'sh8000_0000 : d[31:0]);
        m1b[p] = sx(a[4]);
      end
    if (lut_f1)
      for (int p = 0; p < LP; p++) begin
        m1a[LP + p] = {1'b0, lw[p][63:32]} - {1'b0, lw[p][31:0]};
        m1b[LP + p] = {1'b0, lq[p].fr};
      end
    for (int l = 0; l < L; l++) pr1[l] = m1a[l] * m1b[l];

    // Slot 2
    for (int l = 0; l < L; l++) begin
      automatic int h = l / 2;
      if (p2_v && ps == PS_NORM) begin       // (x * inv, normalized) * w
        m2a[l] = sx(sat32(rs(pr1_r[l], 44 - k_sh)));
        m2b[l] = sx(pr2_r[l][31:0]);
      end
      if (p1_v && ps == PS_ROPE) begin      // lane 2h: x1 * sin, lane 2h + 1: x1 * cos
        m2a[l] = sx(xa[2 * h + 1]);
        m2b[l] = l % 2 == 0 ? sx(xc[8 * int'(p1_rh) + h]) : sx(xb[8 * int'(p1_rh) + h]);
      end
      if (ps == PS_SILU && l >= LP && l < 3 * LP) begin
        automatic int p = l % LP;
        if (lut_f2 && l < 2 * LP) begin
          m2a[l] = sx(xa[int'(g2) * LP + p]);
          m2b[l] = sx(32'(interp(f1_lo[p], f1_pr[p], 16 - int'(a[6]))));   // sigmoid
        end
        if (lut_f3 && l >= 2 * LP) begin
          m2a[l] = sx(sat32(rs(f2_r[p], 30)));
          m2b[l] = sx(xb[int'(g3) * LP + p]);
        end
      end
      pr2[l] = m2a[l] * m2b[l];
    end

    // LUT lookups of this cycle (their reads in the block above)
    if (lut_issue)
      for (int p = 0; p < LP; p++) begin
        automatic int l = int'(gi) * LP + p;
        lk_now[p] = ps == PS_EXP ? exp_idx(pr1[p], int'(a[5]))
                                 : sig_idx(xa[l], a[5], int'(a[6]));
        if (!lmask[l]) lk_now[p].idx = '0;      // past n: keep the rows in range
      end

    // Results: stage 2 (stage 3 for NORM), and LUT rows
    ss = '0;  esum = '0;
    o_we = 1'b0;  o_wa = '0;  o_wd = '0;  o_be = '1;

    if (p2_v) begin
      o_we = ps == PS_DEQUANT || ps == PS_QOUT || ps == PS_ROPE ||
             ps == PS_SCALE || ps == PS_MULSC || ps == PS_ADD;
      o_wa = ps == PS_QOUT ? RW'(p2_c >> 2) : RW'(p2_c);
      if (ps == PS_QOUT) o_be = '0;
      for (int l = 0; l < L; l++) begin
        automatic int b = 16 * int'(p2_c[1:0]) + l;      // QOUT: byte of the row
        case (ps)
          PS_DEQUANT: o_wd[32 * l +: 32] = sat32(rs(pr1_r[l], int'(a[3]) - 16));
          PS_SS:      if (p2_m[l]) ss += 128'(pr1_r[l]);
          PS_QOUT: if (p2_m[l]) begin
            automatic logic signed [63:0] q = rs(pr1_r[l], qb + 23);
            o_wd[8 * b +: 8] = q > 127 ? 8'sd127 : q < -127 ? -8'sd127 : q[7:0];
            o_be[b] = 1'b1;
          end
          PS_ROPE:    o_wd[32 * l +: 32] = l % 2 == 0 ? sat32(rs(pr1_r[l] - pr2_r[l], 30))
                                                      : sat32(rs(pr1_r[l] + pr2_r[l], 30));
          PS_SCALE: begin
            automatic logic signed [63:0] y = rs(pr1_r[l], 30);
            o_wd[32 * l +: 32] = y[31:0];
          end
          PS_MULSC:   o_wd[32 * l +: 32] = sat32(rs(pr1_r[l], int'(pr2_r[l][31:0])));
          PS_ADD:     o_wd[32 * l +: 32] = sat32(pr1_r[l]);
          default: ;                    // MAX, QMAX, AMAX in stage 1, NORM in stage 3
        endcase
      end
    end
    if (p3_v && ps == PS_NORM) begin
      o_we = 1'b1;
      o_wa = RW'(p3_c);
      for (int l = 0; l < L; l++) o_wd[32 * l +: 32] = sat32(rs(pr2_r[l], 16));
    end

    if (lut_f2 && ps == PS_EXP)
      for (int p = 0; p < LP; p++) begin
        ye[p] = exp_fin(interp(f1_lo[p], f1_pr[p], 16 - int'(a[5])), f1_nn[p]);
        if (lmask[int'(g2) * LP + p]) esum += 64'(ye[p]);
      end
    if (lut_f3)
      for (int p = 0; p < LP; p++)
        yl[p] = ps == PS_EXP ? f2_r[p][31:0] : sat32(rs(pr2[2 * LP + p], 16));
    if (yw_v) begin
      o_we = 1'b1;
      o_wa = RW'(yw_c);
      for (int l = 0; l < L; l++) o_wd[32 * l +: 32] = yrow[l];
    end
  end

  // Row max (MAX) and max |x| (QMAX) over the valid lanes: trees of pairs
  logic signed [31:0] m_;
  logic [63:0]        qm_;
  always_comb begin
    automatic logic               t_ok [L];
    automatic logic signed [31:0] t_v  [L];
    automatic logic [32:0]        t_q  [L];
    for (int l = 0; l < L; l++) begin
      t_ok[l] = p1_m[l];
      t_v[l]  = xa[l];
      t_q[l]  = xa[l] < 0 ? 33'(-34'(xa[l])) : 33'(xa[l]);
    end
    for (int w = L / 2; w >= 1; w /= 2)
      for (int k = 0; k < w; k++) begin
        if (t_ok[k + w] && (!t_ok[k] || t_v[k + w] > t_v[k])) t_v[k] = t_v[k + w];
        if (t_ok[k + w] && (!t_ok[k] || t_q[k + w] > t_q[k])) t_q[k] = t_q[k + w];
        t_ok[k] = t_ok[k] || t_ok[k + w];
      end
    m_  = t_ok[0] && t_v[0] > mx ? t_v[0] : mx;
    qm_ = t_ok[0] && 64'(t_q[0]) > qm ? 64'(t_q[0]) : qm;
  end

  // Argmax over the lanes: a tree of pairs (4 levels, not a 16-step chain).
  // Ties: the first (lowest index) of the largest.
  logic [31:0] amax_i;
  always_comb begin
    automatic logic               t_ok [L];
    automatic logic signed [31:0] t_v  [L];
    automatic logic [31:0]        t_i  [L];
    for (int l = 0; l < L; l++) begin
      t_ok[l] = best_ok[l];  t_v[l] = best_v[l];  t_i[l] = best_i[l];
    end
    for (int w = L / 2; w >= 1; w /= 2)
      for (int k = 0; k < w; k++)
        if (t_ok[k + w] && (!t_ok[k] || t_v[k + w] > t_v[k] ||
                            t_v[k + w] == t_v[k] && t_i[k + w] < t_i[k])) begin
          t_ok[k] = 1'b1;  t_v[k] = t_v[k + w];  t_i[k] = t_i[k + w];
        end
    amax_i = t_ok[0] ? t_i[0] : 32'd0;
  end

  // ---- Main ---------------------------------------------------------------------------------
  always_ff @(posedge clk) begin
    if (rst) begin
      busy <= 1'b0;
      ph <= PH_IDLE;
      rd_out <= '0;  tag_h <= '0;  tag_t_ <= '0;
      wf_h <= '0;  wf_t <= '0;  wf_n <= '0;
      n_aw <= '0;  n_b <= '0;
      p1_v <= 1'b0;  p2_v <= 1'b0;  p3_v <= 1'b0;  p3_last <= 1'b0;  s1_v <= 1'b0;
      lf1_v <= 1'b0;  lf2_v <= 1'b0;  lf3_v <= 1'b0;  yw_v <= 1'b0;  fl_v <= 1'b0;  iss_more <= 1'b0;
    end else begin
      automatic logic wf_push = 1'b0;
      automatic wbeat_t wr = '0;

      // Command
      if (cmd_valid && cmd_ready) begin
        busy <= 1'b1;
        n_aw <= '0;  n_b <= '0;
        op <= op_t'(cmd[0][3:0]);
        for (int k = 0; k < 11; k++) a[k] <= cmd[k + 2];
        if (!ok) ph <= PH_ACK;          // a bad command completes at once
        else begin
          ph <= PH_LOAD;
          is_st <= '0;
          is_addr <= {cmd[2][31:6], 6'b0};
          case (cmd[0][3:0])
            OP_DEQUANT: begin
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: cmd[3]};
              n_st <= 2'd1;
            end
            OP_RMSNORM: begin
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: 4 * cmd[4]};
              st[1] <= '{dst: 2'd1, addr: cmd[3], bytes: 4 * cmd[4]};
              n_st <= 2'd2;
            end
            OP_QUANTIZE: begin
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: 4 * cmd[3]};
              n_st <= 2'd1;
            end
            OP_ROPE: begin
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: 4 * cmd[5]};
              st[1] <= '{dst: 2'd1, addr: cmd[3], bytes: 2 * cmd[6]};
              st[2] <= '{dst: 2'd2, addr: cmd[4], bytes: 2 * cmd[6]};
              n_st <= 2'd3;
            end
            OP_SOFTMAX: begin
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: 4 * cmd[3]};
              st[1] <= '{dst: 2'd2, addr: cmd[5], bytes: 4 * ((32'd1 << cmd[7]) + 1)};
              n_st <= 2'd2;
            end
            OP_MULSC: begin
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: 4 * cmd[5]};
              st[1] <= '{dst: 2'd1, addr: cmd[3], bytes: 4 * cmd[5]};
              st[2] <= '{dst: 2'd2, addr: cmd[4], bytes: 4 * cmd[5]};
              n_st <= 2'd3;
            end
            OP_SILU: begin
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: 4 * cmd[4]};
              st[1] <= '{dst: 2'd1, addr: cmd[3], bytes: 4 * cmd[4]};
              st[2] <= '{dst: 2'd2, addr: cmd[6], bytes: 4 * ((2 * cmd[7] << cmd[8]) + 1)};
              n_st <= 2'd3;
            end
            OP_ADD: begin
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: 4 * cmd[4]};
              st[1] <= '{dst: 2'd1, addr: cmd[3], bytes: 4 * cmd[4]};
              n_st <= 2'd2;
            end
            default: begin              // ARGMAX: first chunk
              st[0] <= '{dst: 2'd0, addr: cmd[2], bytes: 4 * (cmd[3] > MAX_N ? MAX_N : cmd[3])};
              n_st <= 2'd1;
              chunk <= '0;
              for (int l = 0; l < L; l++) best_ok[l] <= 1'b0;
            end
          endcase
        end
      end else if (done) begin
        busy <= 1'b0;
        ph <= PH_IDLE;
      end

      // ---- Load ----
      if (ar_fire) begin
        tags[tag_t_] <= '{s: is_st, beat: is_addr};
        tag_t_ <= tag_t_ + 1'b1;
        if (is_addr == st_last) begin
          is_st <= is_st + 1'b1;
          if (32'(is_st) + 1 < 32'(n_st)) is_addr <= {st[is_st + 1].addr[31:6], 6'b0};
        end else is_addr <= is_addr + 64;
      end
      if (r_fire) begin
        ld_hold <= axi_resp.r.data;
        tag_h <= tag_h + 1'b1;
      end
      fl_v <= fl_set;
      if (fl_set) begin
        fl_dst  <= rsm.dst;
        fl_row  <= RW'(rk);
        fl_data <= ld_tail;
      end
      rd_out <= rd_out + (RDW+1)'(ar_fire) - (RDW+1)'(r_fire);

      // Load finished: the op's first pass
      if (busy && ph == PH_LOAD && is_st == n_st && rd_out == 0 && !r_fire && !fl_v) begin
        case (op)
          OP_DEQUANT:  start_pass(PS_DEQUANT, 0, n - 1);
          OP_RMSNORM:  begin acc64 <= '0; start_pass(PS_SS, 0, n - 1); end
          OP_QUANTIZE: begin grp <= '0; quant_group(0); end
          OP_ROPE:     begin rope_mod <= '0; start_pass(PS_ROPE, 0, n - 1); end
          OP_SOFTMAX:  begin mx <= 32'sh8000_0000; start_pass(PS_MAX, 0, n - 1); end
          OP_MULSC:    start_pass(PS_MULSC, 0, n - 1);
          OP_SILU:     start_pass(PS_SILU, 0, n - 1);
          OP_ADD:      start_pass(PS_ADD, 0, n - 1);
          default:     start_pass(PS_AMAX, chunk * MAX_N,
                                  (a[1] - chunk * MAX_N > MAX_N ? (chunk + 1) * MAX_N : a[1]) - 1);
        endcase
      end

      // ---- Passes: read a row; stage 1 multiplies, stage 2 finishes and writes, stage 3 ends ----
      if (iss) begin
        p1_c  <= c;
        for (int l = 0; l < L; l++) p1_m[l] <= c * L + 32'(l) >= i_lo && c * L + 32'(l) <= i_hi;
        p1_rh <= rope_mod[4];
        p1_cp <= ps == PS_ROPE ? rope_row[0] : c[0];
        if (c == c_end) iss_more <= 1'b0;
        else c <= c + 1;
        if (ps == PS_ROPE) rope_mod <= (rope_mod + 16 == a[4]) ? 32'd0 : rope_mod + 16;
      end
      p1_v <= iss;
      p2_v <= p1_v;
      p2_c <= p1_c;
      p2_m <= p1_m;
      p3_v <= p2_v;
      p3_c <= p2_c;
      p3_last <= p2_v && p2_c == c_end;

      if (p1_v) begin
        for (int l = 0; l < L; l++) begin
          if (ps == PS_AMAX && p1_m[l] && (!best_ok[l] || xa[l] > best_v[l])) begin
            best_ok[l] <= 1'b1;
            best_v[l]  <= xa[l];
            best_i[l]  <= p1_c * L + 32'(l);
          end
          pr1_r[l] <= ps == PS_ADD   ? 64'(xa[l]) + 64'(xb[l]) : pr1[l];
          pr2_r[l] <= ps == PS_NORM  ? 64'(xb[l]) :
                      ps == PS_MULSC ? 64'(int'(int'(xc[l]) - (int'(a[4]) - 16))) : pr2[l];
        end
        case (ps)
          PS_MAX:  mx <= m_;
          PS_QMAX: qm <= qm_;
          default: ;
        endcase
      end
      if (p2_v && ps == PS_NORM) pr2_r <= pr2;  // never with stage 1: NORM rows every other cycle
      if (p2_v && ps == PS_SS) ss_r <= 72'(ss);
      if (p3_v && ps == PS_SS)
        acc64 <= (128'(acc64) + 128'(ss_r) > 128'sh7FFF_FFFF_FFFF_FFFF) ? 64'sh7FFF_FFFF_FFFF_FFFF
                                                                       : 64'(128'(acc64) + 128'(ss_r));
      if (p3_last) begin
        case (ps)
          PS_SS: begin
            // v = ss / n + eps, then 1 / sqrt(v), normalized
            automatic logic signed [127:0] tot = 128'(acc64) + 128'(ss_r);
            automatic logic [63:0] s64 = tot > 128'sh7FFF_FFFF_FFFF_FFFF ? 64'h7FFF_FFFF_FFFF_FFFF : tot[63:0];
            start_div(D_SSN, s64, 64'(n), 7'd64);
          end
          PS_MAX:  begin acc64 <= '0; start_pass(PS_EXP, 0, n - 1); end
          PS_QMAX: begin
            automatic logic [63:0] m = qm > 64'h7FFF_FFFF ? 64'h7FFF_FFFF : qm;
            automatic int b = bitlen64(m);
            qm <= m;
            qb <= b;
            start_div(D_QUANT, 64'd127 << (b + 23), m, 7'd31);           // < 127 * 2**24
          end
          PS_QOUT: begin
            // q_es 1: one more row than beats (each beat spans two rows)
            st_i <= '0;
            st_end <= a[4] == 1 ? ((i_hi - i_lo + 64) >> 6) + 1 : i_hi - i_lo + 1;
            ph <= PH_STORE_Q;
          end
          PS_AMAX:
            if ((chunk + 1) * MAX_N < a[1]) argmax_chunk(chunk + 1);
            else ph <= PH_STORE_W;
          default: start_store(4 * n);            // DEQUANT, NORM, ROPE, SCALE, MULSC, ADD
        endcase
      end

      // ---- LUT passes: by row, LP lookups per cycle ----
      // Step 0 reads the first row; steps 1..LG read the LUT for group
      // step - 1; finish stages 1, 2, 3 take group step - 2, - 3, - 4.
      // Step LG + 3 finishes the last group and reads the next row; the
      // finished row is written the cycle after. After the last row, one
      // more step (the write) before the division or store.
      lf1_v <= lut_issue;
      lf2_v <= lf1_v;
      lf3_v <= lf2_v;
      gi <= lut_issue ? gi + 1'b1 : '0;
      g1 <= gi;
      g2 <= g1;
      g3 <= g2;
      yw_v <= lut_f3 && lstep == 5'(LG + 3);
      if (lut_row)
        for (int l = 0; l < L; l++) lmask[l] <= (lstep == 0 ? c : c + 1) * L + 32'(l) <= i_hi;
      if (busy && ph == PH_PASS && lut_ps) begin
        if (lut_issue) lq <= lk_now;
        if (lut_f1)
          for (int p = 0; p < LP; p++) begin
            f1_lo[p] <= lw[p][31:0];
            f1_pr[p] <= pr1[LP + p];
            f1_nn[p] <= lq[p].nn;
          end
        if (lut_f2) begin
          for (int p = 0; p < LP; p++) f2_r[p] <= ps == PS_EXP ? 64'(ye[p]) : pr2[LP + p];
          es_r <= esum;
        end
        if (lut_f3)
          for (int p = 0; p < LP; p++) yrow[int'(g3) * LP + p] <= yl[p];
        if (lut_f3 && ps == PS_EXP) acc64 <= acc64 + es_r;
        if (lstep < 5'(LG + 3)) lstep <= lstep + 1;
        else if (lstep == 5'(LG + 3)) begin
          yw_c <= c;
          if (c != c_end) begin
            c <= c + 1;
            lstep <= 5'd1;
          end else lstep <= lstep + 1;
        end else if (ps == PS_EXP) start_div(D_RECIP, 64'd1 << 46, 64'(acc64), 7'd31);  // <= 2**30
        else start_store(4 * n);
      end

      // ---- Divider ----
      if (busy && ph == PH_DIV) begin
        if (dv_i != 0) begin
          automatic logic [64:0] r2 = {dv_r[63:0], dv_n[dv_i - 1]};
          if (r2 >= {1'b0, dv_d}) begin
            dv_r <= r2 - {1'b0, dv_d};
            dv_q[dv_i - 1] <= 1'b1;
          end else dv_r <= r2;
          dv_i <= dv_i - 1;
        end else
          case (div_what)
            D_SSN: begin
              automatic logic [63:0] v = dv_q + 64'($unsigned(a[4]));
              automatic int k = (62 - bitlen64(v)) / 2;
              if (k < 0) k = 0;
              k_sh <= k;
              sq_v <= v << (2 * k);
              sq_r <= '0;
              sq_bit <= 64'd1 << 62;
              ph <= PH_SQRT;
            end
            D_INV:   begin inv <= dv_q[31:0]; start_pass(PS_NORM, 0, n - 1); end
            D_RECIP: begin recip <= dv_q[31:0]; start_pass(PS_SCALE, 0, n - 1); end
            default: begin inv <= dv_q[31:0]; start_pass(PS_QOUT, i_lo, i_hi); end
          endcase
      end

      // ---- Square root: floor(sqrt(sq_v)), as isqrt64 in ops.c ----
      if (busy && ph == PH_SQRT) begin
        if (sq_bit > sq_v && sq_r == 0 && sq_bit != 0) sq_bit <= sq_bit >> 2;
        else if (sq_bit != 0) begin
          if (sq_v >= sq_r + sq_bit) begin
            sq_v <= sq_v - (sq_r + sq_bit);
            sq_r <= (sq_r >> 1) + sq_bit;
          end else sq_r <= sq_r >> 1;
          sq_bit <= sq_bit >> 2;
        end else start_div(D_INV, 64'd1 << 60, sq_r, 7'd31);
      end

      // ---- Stores: read a row of O, write it the next cycle ----
      if (s_iss) begin
        st_i <= st_i + 1;
        s1_i <= st_i;
      end
      s1_v <= s_iss;

      if (s1_v && ph == PH_STORE) begin
        // Row s1_i of O to y
        automatic logic [31:0] y = op == OP_DEQUANT ? a[4] : op == OP_RMSNORM ? a[3] :
                                   op == OP_ROPE ? a[5] : op == OP_SOFTMAX ? a[2] :
                                   op == OP_MULSC ? a[5] : a[3];
        wr.addr = y + (s1_i << 6);
        wr.data = o_rd;
        for (int k = 0; k < 64; k++) wr.strb[k] = 64 * s1_i + 32'(k) < 4 * n;
        wf_push = 1'b1;
        if (s1_i + 1 == st_end) ph <= PH_ACK;
      end

      if (s1_v && ph == PH_STORE_Q) begin
        // Quantize: the group's bytes (O[i_lo..i_hi]), by beats (q_es 1) or one at a time
        automatic logic [31:0] base = a[3] + grp * a[5];
        if (a[4] == 1) begin
          // Beat t: rows t and t + 1 (from the group's row), rotated by i_lo
          automatic logic [31:0] t = s1_i - 1;
          s_hold <= o_rd;
          if (s1_i != 0) begin
            wr.addr = base + (t << 6);
            wr.data = 512'({o_rd, s_hold} >> {i_lo[5:0], 3'b0});
            for (int k = 0; k < 64; k++) wr.strb[k] = 64 * t + 32'(k) <= i_hi - i_lo;
            wf_push = 1'b1;
          end
        end else begin
          automatic logic [31:0] ad = base + s1_i * a[4];
          automatic logic [31:0] j  = i_lo + s1_i;
          wr.addr = {ad[31:6], 6'b0};
          wr.data[8 * ad[5:0] +: 8] = o_rd[8 * j[5:0] +: 8];
          wr.strb[ad[5:0]] = 1'b1;
          wf_push = 1'b1;
        end
        if (s1_i + 1 == st_end) begin
          ph <= PH_STORE_S;
          st_i <= '0;
        end
      end

      if (busy && ph == PH_STORE_S && wf_room) begin
        // Quantize: the group's scale pair: (max as a pair) * INV127
        automatic pair_t pm = pair_mul(32'(qm << (31 - qb)), 32'(31 - qb), a[9], a[10]);
        automatic logic [31:0] ad = (st_i == 0 ? a[6] : a[7]) + grp * a[8];
        wr.addr = {ad[31:6], 6'b0};
        wr.data[32 * ad[5:2] +: 32] = st_i == 0 ? pm.m : pm.e;
        wr.strb[4 * ad[5:2] +: 4] = 4'hF;
        wf_push = 1'b1;
        st_i <= st_i + 1;
        if (st_i == 1) begin
          if (i_hi + 1 < a[1]) begin
            grp <= grp + 1;
            quant_group(i_hi + 1);
          end else ph <= PH_ACK;
        end
      end

      if (busy && ph == PH_STORE_W && wf_room) begin
        // Argmax: the index
        wr.addr = {a[2][31:6], 6'b0};
        wr.data[32 * a[2][5:2] +: 32] = amax_i;
        wr.strb[4 * a[2][5:2] +: 4] = 4'hF;
        wf_push = 1'b1;
        ph <= PH_ACK;
      end

      // ---- Write FIFO ----
      if (wf_push) begin
        wf[wf_t] <= wr;
        wf_t <= wf_t + 1'b1;
      end
      if (aw_fire) begin
        wf_h <= wf_h + 1'b1;
        n_aw <= n_aw + 1;
      end
      if (b_fire) n_b <= n_b + 1;
      wf_n <= wf_n + ($clog2(WFD)+1)'(wf_push) - ($clog2(WFD)+1)'(aw_fire);
    end
  end

endmodule
