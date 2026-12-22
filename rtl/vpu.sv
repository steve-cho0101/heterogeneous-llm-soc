// vpu.sv
// The VPU: element-wise fixed-point operations on vectors in memory, bit for
// bit as ref/fixed_ops.py (and sw/llm/ops.c). Front: cmd_queue (unit 2).
//
// Each command loads its operands into local buffers (DMA; any alignment),
// runs one or more passes over them, 16 int32 lanes per cycle, with a
// sequential scalar unit (64-bit divide, square root) for the one value per
// vector or group that needs it, then writes the result.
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
// of 16. Bad commands set STATUS bit 0 and still complete.

module vpu
  import soc_pkg::*;
#(
  parameter int MAX_N    = 1024,        // elements per vector (int32)
  parameter int RD_DEPTH = 64           // reads in flight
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
  localparam int BW    = $clog2(NBUF);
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
      OP_SOFTMAX:  return c[3] != 0 && c[3] <= MAX_N && c[4][5:0] == 0 && c[7] >= 1 && c[7] <= 16;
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

  // ---- Buffers ---------------------------------------------------------------------
  // A, B, C: operands (byte arrays, loaded realigned); O: results
  logic [7:0] buf_a [NBUF];
  logic [7:0] buf_b [NBUF];
  logic [7:0] buf_c [NBUF];
  logic [7:0] buf_o [NBUF];

  function automatic logic signed [31:0] wa(int i);
    return {buf_a[4 * i + 3], buf_a[4 * i + 2], buf_a[4 * i + 1], buf_a[4 * i]};
  endfunction
  function automatic logic signed [31:0] wb(int i);
    return {buf_b[4 * i + 3], buf_b[4 * i + 2], buf_b[4 * i + 1], buf_b[4 * i]};
  endfunction
  function automatic logic signed [31:0] wc(int i);
    return {buf_c[4 * i + 3], buf_c[4 * i + 2], buf_c[4 * i + 1], buf_c[4 * i]};
  endfunction
  function automatic logic signed [31:0] wo(int i);
    return {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]};
  endfunction

  // ---- Element functions --------------------------------------------------------------
  function automatic logic signed [31:0] exp_neg(logic signed [31:0] d, logic signed [31:0] log2e,
                                                 int bits);
    logic signed [63:0] y, nn, v, lo, hi, s;
    int sh, idx, fr;
    y  = rs(mul(d, log2e), 30);
    nn = y >>> 16;
    sh = 16 - bits;
    idx = int'(y[15:0]) >> sh;
    fr  = int'(y[15:0]) & ((1 << sh) - 1);
    lo = 64'($unsigned(wc(idx)));          // LUTs are uint32
    hi = 64'($unsigned(wc(idx + 1)));
    v  = lo + rs((hi - lo) * 64'(fr), sh);
    s  = 64'sd14 - nn;
    return s > 62 ? 32'sd0 : 32'(rs(v, int'(s)));
  endfunction

  function automatic logic signed [31:0] sigmoid_q30(logic signed [31:0] x, logic signed [31:0] range,
                                                     int step_bits);
    logic signed [63:0] u, top, lo, hi;
    int sh, idx, fr;
    u   = 64'(x) + (64'(range) <<< 16);
    top = ((64'sd2 * 64'(range)) <<< 16) - 1;
    if (u < 0)   u = 0;
    if (u > top) u = top;
    sh  = 16 - step_bits;
    idx = int'(u >>> sh);
    fr  = int'(u[31:0]) & ((1 << sh) - 1);
    lo = 64'($unsigned(wc(idx)));          // LUTs are uint32
    hi = 64'($unsigned(wc(idx + 1)));
    return 32'(lo + rs((hi - lo) * 64'(fr), sh));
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
  logic [31:0] c, c_end;                // beat counter of a pass, last beat
  logic [31:0] i_lo, i_hi;              // element range of a pass (inclusive)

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

  // Scalars
  logic signed [63:0] acc64;            // sum of squares / sum of exps
  logic signed [31:0] mx;               // max
  logic [63:0]        qm;               // quantize: max |x|
  logic signed [31:0] inv, recip;       // rmsnorm 1/rms, softmax 1/sum, quantize 127/max
  int                 k_sh;             // rmsnorm normalization shift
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
  logic [31:0] st_i, st_end;            // store counter
  wire  wf_room = wf_n != ($clog2(WFD)+1)'(WFD);

  // ---- Load: issue ------------------------------------------------------------------
  wire  [31:0] st_first = {st[is_st].addr[31:6], 6'b0};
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

  // ---- Next steps after a pass, division or store ---------------------------------------
  // Start a pass over elements lo..hi
  task automatic start_pass(pass_t p, logic [31:0] lo, logic [31:0] hi);
    ph   <= PH_PASS;
    ps   <= p;
    i_lo <= lo;
    i_hi <= hi;
    c    <= lo >> 4;
    c_end <= hi >> 4;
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

  // ---- Lanes of the current pass (combinational), and their reductions --------------------
  logic                lane_v [L];
  int                  lane_i [L];
  always_comb
    for (int l = 0; l < L; l++) begin
      lane_i[l] = int'(c) * L + l;
      lane_v[l] = 32'(lane_i[l]) >= i_lo && 32'(lane_i[l]) <= i_hi;
    end

  // Argmax ties: the first (lowest index) of the largest
  logic [31:0] amax_i;
  always_comb begin
    automatic logic signed [31:0] bv = '0;
    automatic logic found = 1'b0;
    amax_i = '0;
    for (int l = 0; l < L; l++)
      if (best_ok[l] && (!found || best_v[l] > bv || best_v[l] == bv && best_i[l] < amax_i)) begin
        found = 1'b1;
        bv = best_v[l];
        amax_i = best_i[l];
      end
  end

  // ---- Main ---------------------------------------------------------------------------------
  always_ff @(posedge clk) begin
    if (rst) begin
      busy <= 1'b0;
      ph <= PH_IDLE;
      rd_out <= '0;  tag_h <= '0;  tag_t_ <= '0;
      wf_h <= '0;  wf_t <= '0;  wf_n <= '0;
      n_aw <= '0;  n_b <= '0;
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
        automatic tag_t t = tags[tag_h];
        for (int k = 0; k < 64; k++) begin
          automatic logic [31:0] ba = t.beat + 32'(k);
          automatic logic [31:0] off = ba - st[t.s].addr;
          if (ba >= st[t.s].addr && off < st[t.s].bytes)
            case (st[t.s].dst)
              2'd0:    buf_a[off[BW-1:0]] <= axi_resp.r.data[8 * k +: 8];
              2'd1:    buf_b[off[BW-1:0]] <= axi_resp.r.data[8 * k +: 8];
              default: buf_c[off[BW-1:0]] <= axi_resp.r.data[8 * k +: 8];
            endcase
        end
        tag_h <= tag_h + 1'b1;
      end
      rd_out <= rd_out + (RDW+1)'(ar_fire) - (RDW+1)'(r_fire);

      // Load finished: the op's first pass
      if (busy && ph == PH_LOAD && is_st == n_st && rd_out == 0 && !r_fire) begin
        case (op)
          OP_DEQUANT:  start_pass(PS_DEQUANT, 0, n - 1);
          OP_RMSNORM:  begin acc64 <= '0; start_pass(PS_SS, 0, n - 1); end
          OP_QUANTIZE: begin grp <= '0; quant_group(0); end
          OP_ROPE:     begin rope_mod <= '0; start_pass(PS_ROPE, 0, n - 1); end
          OP_SOFTMAX:  begin mx <= wa(0); start_pass(PS_MAX, 0, n - 1); end
          OP_MULSC:    start_pass(PS_MULSC, 0, n - 1);
          OP_SILU:     start_pass(PS_SILU, 0, n - 1);
          OP_ADD:      start_pass(PS_ADD, 0, n - 1);
          default:     start_pass(PS_AMAX, chunk * MAX_N,
                                  (a[1] - chunk * MAX_N > MAX_N ? (chunk + 1) * MAX_N : a[1]) - 1);
        endcase
      end

      // ---- Passes: one beat (16 elements) per cycle ----
      if (busy && ph == PH_PASS) begin
        automatic logic signed [127:0] ss = '0;
        automatic logic signed [63:0]  esum = '0;
        automatic logic signed [31:0]  m_ = mx;
        automatic logic [63:0]         qm_ = qm;
        for (int l = 0; l < L; l++) begin
          automatic int i = lane_i[l];
          if (lane_v[l]) begin
            automatic int j = i - int'(i_lo);     // element within the pass range
            case (ps)
              PS_DEQUANT: begin
                automatic logic signed [31:0] y = sat32(rs(mul(32'($signed(buf_a[i])), a[2]), int'(a[3]) - 16));
                {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]} <= y;
              end
              PS_SS: ss += 128'(mul(wa(i), wa(i)));
              PS_NORM: begin
                automatic logic signed [31:0] z = sat32(rs(mul(wa(i), inv), 44 - k_sh));
                automatic logic signed [31:0] y = sat32(rs(mul(z, wb(i)), 16));
                {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]} <= y;
              end
              PS_QMAX: begin
                automatic logic signed [63:0] x = 64'(wa(i));
                automatic logic [63:0] ab = x < 0 ? 64'(-x) : 64'(x);
                if (ab > qm_) qm_ = ab;
              end
              PS_QOUT: begin
                automatic logic signed [63:0] v = rs(mul(wa(i), inv), qb + 23);
                buf_o[j] <= v > 127 ? 8'sd127 : v < -127 ? -8'sd127 : v[7:0];
              end
              PS_ROPE: if (l % 2 == 0) begin
                automatic int jj = (int'(rope_mod) + l) / 2;
                automatic logic signed [31:0] x0 = wa(i), x1 = wa(i + 1), cs = wb(jj), sn = wc(jj);
                automatic logic signed [31:0] y0 = sat32(rs(mul(x0, cs) - mul(x1, sn), 30));
                automatic logic signed [31:0] y1 = sat32(rs(mul(x0, sn) + mul(x1, cs), 30));
                {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]} <= y0;
                {buf_o[4 * i + 7], buf_o[4 * i + 6], buf_o[4 * i + 5], buf_o[4 * i + 4]} <= y1;
              end
              PS_MAX: if (wa(i) > m_) m_ = wa(i);
              PS_EXP: begin
                automatic logic signed [63:0] d = 64'(wa(i)) - 64'(mx);
                automatic logic signed [31:0] e =
                  exp_neg(d < -64'sd2147483648 ? 32'sh8000_0000 : d[31:0], a[4], int'(a[5]));
                {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]} <= e;
                esum += 64'(e);
              end
              PS_SCALE: begin
                automatic logic signed [63:0] v = rs(mul(wo(i), recip), 30);
                {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]} <= v[31:0];
              end
              PS_MULSC: begin
                automatic logic signed [31:0] y = sat32(rs(mul(wa(i), wb(i)), int'(wc(i)) - (int'(a[4]) - 16)));
                {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]} <= y;
              end
              PS_SILU: begin
                automatic logic signed [31:0] sg = sigmoid_q30(wa(i), a[5], int'(a[6]));
                automatic logic signed [31:0] s  = sat32(rs(mul(wa(i), sg), 30));
                automatic logic signed [31:0] y  = sat32(rs(mul(s, wb(i)), 16));
                {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]} <= y;
              end
              PS_ADD: begin
                automatic logic signed [31:0] y = sat32(64'(wa(i)) + 64'(wb(i)));
                {buf_o[4 * i + 3], buf_o[4 * i + 2], buf_o[4 * i + 1], buf_o[4 * i]} <= y;
              end
              default: begin            // PS_AMAX: element i of the vector is A[j]
                automatic logic signed [31:0] x = wa(j);
                if (!best_ok[l] || x > best_v[l]) begin
                  best_ok[l] <= 1'b1;
                  best_v[l]  <= x;
                  best_i[l]  <= 32'(i);
                end
              end
            endcase
          end
        end

        // Reductions and the end of the pass
        case (ps)
          PS_SS:   acc64 <= (128'(acc64) + ss > 128'sh7FFF_FFFF_FFFF_FFFF) ? 64'sh7FFF_FFFF_FFFF_FFFF
                                                                        : 64'(128'(acc64) + ss);
          PS_MAX:  mx <= m_;
          PS_EXP:  acc64 <= acc64 + esum;
          PS_QMAX: qm <= qm_;
          default: ;
        endcase
        if (ps == PS_ROPE) rope_mod <= (rope_mod + 16 == a[4]) ? 32'd0 : rope_mod + 16;

        if (c != c_end) c <= c + 1;
        else
          case (ps)
            PS_SS: begin
              // v = ss / n + eps, then 1 / sqrt(v), normalized
              automatic logic signed [127:0] tot = 128'(acc64) + ss;
              automatic logic [63:0] s64 = tot > 128'sh7FFF_FFFF_FFFF_FFFF ? 64'h7FFF_FFFF_FFFF_FFFF : tot[63:0];
              start_div(D_SSN, s64, 64'(n), 7'd64);
            end
            PS_MAX:  begin acc64 <= '0; start_pass(PS_EXP, 0, n - 1); end
            PS_EXP:  start_div(D_RECIP, 64'd1 << 46, 64'(acc64 + esum), 7'd31);  // <= 2**30
            PS_QMAX: begin
              automatic logic [63:0] m = qm_ > 64'h7FFF_FFFF ? 64'h7FFF_FFFF : qm_;
              automatic int b = bitlen64(m);
              qm <= m;
              qb <= b;
              start_div(D_QUANT, 64'd127 << (b + 23), m, 7'd31);           // < 127 * 2**24
            end
            PS_QOUT: begin
              st_i <= '0;
              st_end <= a[4] == 1 ? (i_hi - i_lo + 64) >> 6 : i_hi - i_lo + 1;
              ph <= PH_STORE_Q;
            end
            PS_AMAX:
              if ((chunk + 1) * MAX_N < a[1]) argmax_chunk(chunk + 1);
              else ph <= PH_STORE_W;
            default: start_store(4 * n);            // DEQUANT, NORM, ROPE, SCALE, MULSC, SILU, ADD
          endcase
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

      // ---- Stores ----
      if (busy && ph == PH_STORE && wf_room) begin
        // Beat st_i of O to y
        automatic logic [31:0] y = op == OP_DEQUANT ? a[4] : op == OP_RMSNORM ? a[3] :
                                   op == OP_ROPE ? a[5] : op == OP_SOFTMAX ? a[2] :
                                   op == OP_MULSC ? a[5] : a[3];
        automatic logic [31:0] bytes = 4 * n;
        wr.addr = y + (st_i << 6);
        for (int k = 0; k < 64; k++) begin
          wr.data[8 * k +: 8] = buf_o[64 * st_i + 32'(k)];
          wr.strb[k] = 64 * st_i + 32'(k) < bytes;
        end
        wf_push = 1'b1;
        if (st_i + 1 == st_end) ph <= PH_ACK;
        st_i <= st_i + 1;
      end

      if (busy && ph == PH_STORE_Q && wf_room) begin
        // Quantize: the group's bytes, by beats (q_es 1) or one at a time
        automatic logic [31:0] base = a[3] + grp * a[5];
        if (a[4] == 1) begin
          wr.addr = base + (st_i << 6);
          for (int k = 0; k < 64; k++) begin
            wr.data[8 * k +: 8] = buf_o[64 * st_i + 32'(k)];
            wr.strb[k] = 64 * st_i + 32'(k) <= i_hi - i_lo;
          end
        end else begin
          automatic logic [31:0] ad = base + st_i * a[4];
          wr.addr = {ad[31:6], 6'b0};
          wr.data[8 * ad[5:0] +: 8] = buf_o[st_i];
          wr.strb[ad[5:0]] = 1'b1;
        end
        wf_push = 1'b1;
        st_i <= st_i + 1;
        if (st_i + 1 == st_end) begin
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
