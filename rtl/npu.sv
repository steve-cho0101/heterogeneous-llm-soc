// npu.sv
// The NPU: int8 matvec and matmul with int32 accumulation and a Q16.16 rescale
// (`matvec` in ref/fixed_ops.py), on an output-stationary systolic array,
// with its own DMA. Front: cmd_queue (unit registers, FIFO, wait field).
//
// Command MATVEC (opcode 1, 13 words): header, wait, then
//   w, w_stride, rows, cols, x, rm, re, s_stride, vm, ve, y
//   y[r] = sat32(rs(sat32(rs(acc[r] * rm[r], re[r] - 16)) * *vm, *ve)),
//   acc[r] = sum_c w[r * w_stride + c] * x[c]           (int8, int32 sum)
// w, w_stride, x and y are multiples of 64; cols <= MAX_COLS. Row scales:
// s_stride 1, rm and re 64-byte aligned (one per row); or s_stride 0, one
// scale for every row (rm, re word aligned). The vector scale is read from
// memory too (vm, ve word aligned), so a VPU quantize can supply it without
// the CPU reading it. Bad commands set STATUS bit 0
// and still complete.
//
// Command MATMUL (opcode 2, 15 words): n input vectors (tokens), one matrix:
//   as MATVEC, with s_stride | n << 8 (n <= BANKS), then x_stride, y_stride
//   (bytes, multiples of 64). Vector t: x + t * x_stride, y + t * y_stride,
//   scale at vm + 4t, ve + 4t. Same results as n MATVECs, in about the time
//   of one: the prompt's tokens share every weight beat.
//
// Split-K matvec (generation is memory bound: one weight byte per MAC):
// 16 output rows at a time (a group), 64 weight bytes per step.
//   - Array: ROWS x 16 PEs. Column j owns output row 16g + j; array row i
//     owns columns 16i .. 16i + 15 of every 64-byte tile of the input.
//   - Weights: the beat (64 B) of row 16g + j, tile b, loads column j's
//     shift register; its four 16-byte segments feed the column's four PEs
//     one byte per step. Columns load one after another (row-interleaved
//     order: tile b of rows 16g .. 16g + 15, then tile b + 1).
//   - Input: x[64b + 16i + t] enters array row i at step 16b + t and moves
//     one column per step, so it meets column j's byte t (the skew).
//   - Each column restarts at its group's first tile; the step after, its
//     four PE sums are added (the split-K reduction) and leave for the
//     rescale. One output per step, in row order; 16 make one beat of y.
//   - BANKS copies of the 4 x 16 array (16 x 16 PEs) take the same weight
//     bytes, each with its own input vector and rescale. A bank without a
//     vector (all but one in MATVEC) holds still.
// The array steps only when the next weight beat is here (or is zero: rows
// past the end, and 17 zero steps at the end that drain the last group).

module npu
  import soc_pkg::*;
#(
  parameter int MAX_COLS = 1024,        // input length (bytes held)
  parameter int RD_DEPTH = 64,          // beats read ahead
  parameter int BANKS    = 4            // input vectors at a time (MATMUL); at most 4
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

  localparam logic [7:0] OP_MATVEC = 8'd1;
  localparam logic [7:0] OP_MATMUL = 8'd2;
  localparam int ROWS  = 4;             // array rows per bank (split-K): 4 x 16 B = one beat
  localparam int COLS  = 16;            // outputs per group
  localparam int FLUSH = COLS + 1;      // zero steps that drain the last group
  localparam int RDW   = $clog2(RD_DEPTH);
  localparam int SFD   = 4;             // scale FIFO entries (groups)
  localparam int WFD   = 4;             // write FIFO entries (beats)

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

  typedef struct packed {
    logic [31:0] w, ws, rows, cols, x, rm, re, ss, vm, ve, y, xs, ys;
    logic [31:0] nb, ng;                // tiles per row, groups
    logic [2:0]  n;                     // input vectors
  } mv_t;

  mv_t c;
  logic busy;

  wire        c_mm   = cmd[0][7:0] == OP_MATMUL;
  wire [31:0] c_rows = cmd[4], c_cols = cmd[5];
  wire [31:0] c_ss   = c_mm ? {24'b0, cmd[9][7:0]} : cmd[9];
  wire [23:0] c_n    = c_mm ? cmd[9][31:8] : 24'd1;
  wire ok = (cmd[0][7:0] == OP_MATVEC || c_mm && cmd[13][5:0] == 0 && cmd[14][5:0] == 0) &&
            c_n != 0 && c_n <= 24'(BANKS) && cmd[2][5:0] == 0 && cmd[3][5:0] == 0 &&
            cmd[6][5:0] == 0 && cmd[12][5:0] == 0 && cmd[10][1:0] == 0 && cmd[11][1:0] == 0 &&
            c_rows != 0 && c_cols != 0 &&
            c_cols <= MAX_COLS && c_ss <= 1 &&
            (c_ss == 1 ? cmd[7][5:0] == 0 && cmd[8][5:0] == 0 : cmd[7][1:0] == 0 && cmd[8][1:0] == 0);
  assign cmd_ready = !busy;
  assign error = (cmd_valid && cmd_ready && !ok) ? 8'h01 : 8'h00;

  // ---- The walk: what to read, and in what order to use it ---------------------
  // Issue (reads) and dispatch (use) walk the same sequence; reads return in
  // order (one AXI id), so dispatch pairs each item with the next beat.
  typedef enum logic [3:0] { P_X, P_VM, P_VE, P_SM0, P_SE0, P_GSM, P_GSE, P_W, P_FLUSH, P_END } phase_t;
  typedef struct packed {
    phase_t      ph;
    logic [31:0] n;                     // x beat, or flush step
    logic [31:0] g, b;                  // group, tile
    logic [3:0]  j;                     // row in group (column)
    logic [1:0]  t;                     // input vector (x and its scale)
  } pos_t;

  function automatic pos_t first_pos();
    pos_t p = '0;
    p.ph = P_X;
    return p;
  endfunction

  function automatic pos_t group_start(pos_t p, mv_t m, logic [31:0] g);
    p.g = g;  p.b = 0;  p.j = 0;  p.n = 0;
    if (g == m.ng)       p.ph = P_FLUSH;
    else if (m.ss == 1)  p.ph = P_GSM;
    else                 p.ph = P_W;
    return p;
  endfunction

  function automatic pos_t next_pos(pos_t p, mv_t m);
    automatic logic       last_t = 3'(p.t) + 3'd1 == m.n;
    automatic logic [1:0] nxt_t  = last_t ? 2'd0 : p.t + 2'd1;
    case (p.ph)
      P_X:     if (p.n + 1 < m.nb) p.n = p.n + 1;
               else begin p.n = 0; if (last_t) p.ph = P_VM; p.t = nxt_t; end
      P_VM:    begin if (last_t) p.ph = P_VE; p.t = nxt_t; end
      P_VE:    if (!last_t) p.t = nxt_t;
               else if (m.ss == 0) p.ph = P_SM0;
               else p = group_start(p, m, 0);
      P_SM0:   p.ph = P_SE0;
      P_SE0:   p = group_start(p, m, 0);
      P_GSM:   p.ph = P_GSE;
      P_GSE:   p.ph = P_W;
      P_W:     if (p.j != 4'(COLS - 1)) p.j = p.j + 1;
               else if (p.b + 1 < m.nb) begin p.j = 0; p.b = p.b + 1; end
               else p = group_start(p, m, p.g + 1);
      P_FLUSH: if (p.n + 1 < FLUSH) p.n = p.n + 1;
               else p.ph = P_END;
      default: ;
    endcase
    return p;
  endfunction

  function automatic logic row_ok(pos_t p, mv_t m);
    return {p.g[27:0], p.j} < m.rows;
  endfunction

  function automatic logic needs_read(pos_t p, mv_t m);
    case (p.ph)
      P_X, P_VM, P_VE, P_SM0, P_SE0, P_GSM, P_GSE: return 1'b1;
      P_W:     return row_ok(p, m);
      default: return 1'b0;
    endcase
  endfunction

  function automatic logic [31:0] beat_of(logic [31:0] addr);
    return {addr[31:6], 6'b0};
  endfunction

  function automatic logic [31:0] read_addr(pos_t p, mv_t m);
    case (p.ph)
      P_X:     return m.x + 32'(p.t) * m.xs + {p.n[25:0], 6'b0};
      P_VM:    return beat_of(m.vm + {28'b0, p.t, 2'b0});
      P_VE:    return beat_of(m.ve + {28'b0, p.t, 2'b0});
      P_SM0:   return {m.rm[31:6], 6'b0};
      P_SE0:   return {m.re[31:6], 6'b0};
      P_GSM:   return m.rm + {p.g[25:0], 6'b0};
      P_GSE:   return m.re + {p.g[25:0], 6'b0};
      default: return m.w + {p.g[27:0], p.j} * m.ws + {p.b[25:0], 6'b0};
    endcase
  endfunction

  // ---- Issue -------------------------------------------------------------------
  pos_t       ip;                       // next item to issue
  logic [RDW:0] rd_out;                 // reads sent, not yet in the FIFO
  logic [RDW:0] rdf_n;                  // beats in the FIFO
  wire  credit = rd_out + rdf_n < (RDW+1)'(RD_DEPTH);
  wire  i_live = busy && ip.ph != P_FLUSH && ip.ph != P_END;
  wire  i_read = i_live && needs_read(ip, c);

  // ---- Read data FIFO ----------------------------------------------------------
  axi_data_t      rdf [RD_DEPTH];
  logic [RDW-1:0] rdf_h, rdf_t;
  wire            r_fire = axi_resp.r.valid;
  axi_data_t      rd_head;
  assign rd_head = rdf[rdf_h];

  // ---- Dispatch ------------------------------------------------------------------
  pos_t       dp;                       // next item to use
  wire        d_live  = busy && dp.ph != P_END;
  wire        d_data  = needs_read(dp, c);
  wire        d_have  = !d_data || rdf_n != 0;

  // Scale FIFO: one entry (16 m, 16 e) per group when s_stride is 1
  logic [31:0] sf_m [SFD][COLS];
  logic [31:0] sf_e [SFD][COLS];
  logic [$clog2(SFD)-1:0] sf_h, sf_t;
  logic [$clog2(SFD):0]   sf_n;
  logic [31:0] m_beat [COLS];           // GSM beat, until GSE completes the entry
  logic [31:0] k_m, k_e;                // the one scale when s_stride is 0
  logic [31:0] v_m [BANKS], v_e [BANKS];   // the vector scales
  wire  [3:0]  vm_w = c.vm[5:2] + 4'(dp.t);   // their words in the beat
  wire  [3:0]  ve_w = c.ve[5:2] + 4'(dp.t);

  // Write FIFO; the array steps only while it has room for what may come
  logic [$clog2(WFD):0] wf_n;
  wire  room   = wf_n <= ($clog2(WFD)+1)'(WFD - 3);
  wire  is_step = dp.ph == P_W || dp.ph == P_FLUSH;
  wire  d_go   = d_live && d_have && (!is_step || room) && !(dp.ph == P_GSE && sf_n == ($clog2(SFD)+1)'(SFD));
  wire  adv    = d_go && is_step;       // the array steps
  wire  pop_rd = d_go && d_data;

  // ---- Array ---------------------------------------------------------------------
  logic [7:0]  xbuf [BANKS][MAX_COLS];
  logic [7:0]  wreg [COLS][64];         // column shift registers (4 segments of 16)
  logic signed [7:0]  xreg [BANKS][ROWS][COLS];
  logic signed [31:0] acc  [BANKS][ROWS][COLS];
  typedef struct packed { logic valid; logic [31:0] g; } tag_t;
  tag_t        col_tag [COLS];          // the group each column is summing

  // The step that loads a column with its group's first tile marks it; the
  // next step restarts it and captures its old sums
  logic        prev_fresh;
  logic [3:0]  prev_col;
  tag_t        prev_tag;

  wire [3:0]   ld_col   = dp.ph == P_W ? dp.j : dp.n[3:0];
  wire         ld_fresh = dp.ph == P_W ? dp.b == 0 : dp.n < COLS;
  wire         ld_zero  = dp.ph == P_FLUSH || !row_ok(dp, c);
  tag_t        ld_tag;
  assign ld_tag = '{valid: dp.ph == P_W, g: dp.g};

  // Input for array row i of bank v at this step: x_v[64b + 16i + t]
  logic signed [7:0] xin [BANKS][ROWS];
  always_comb
    for (int i = 0; i < ROWS; i++) begin
      automatic logic [31:0] idx = {dp.b[25:0], 6'b0} + 32'(16 * i) + 32'(dp.j);
      for (int v = 0; v < BANKS; v++)
        xin[v][i] = (dp.ph == P_W && idx < c.cols) ? xbuf[v][idx[$clog2(MAX_COLS)-1:0]] : 8'sd0;
    end

  // ---- Rescale pipeline (one output per bank per cycle) -------------------------------------
  // s0: capture -> s1: acc * rm -> s2: t * vm -> s3: y
  logic               s1_v, s2_v, s3_v;
  logic [3:0]         s1_j, s2_j, s3_j;
  logic [31:0]        s1_g, s2_g, s3_g;
  logic signed [63:0] s1_p [BANKS], s2_p [BANKS];
  logic [5:0]         s1_sh;
  logic signed [31:0] s3_y [BANKS];

  function automatic logic signed [63:0] rs(logic signed [63:0] v, logic [5:0] s);
    return (v + (64'sd1 <<< (s - 6'd1))) >>> s;
  endfunction

  function automatic logic signed [31:0] sat32(logic signed [63:0] v);
    if (v > 64'sd2147483647)  return 32'sh7FFF_FFFF;
    if (v < -64'sd2147483648) return 32'sh8000_0000;
    return v[31:0];
  endfunction

  wire               cap_v   = adv && prev_fresh && prev_tag.valid;
  logic signed [31:0] cap_sum [BANKS];
  always_comb
    for (int v = 0; v < BANKS; v++) begin
      cap_sum[v] = '0;
      for (int i = 0; i < ROWS; i++) cap_sum[v] += acc[v][i][prev_col];
    end
  wire [31:0] row_m = c.ss == 1 ? sf_m[sf_h][prev_col] : k_m;
  wire [31:0] row_e = c.ss == 1 ? sf_e[sf_h][prev_col] : k_e;
  wire        sf_pop = cap_v && prev_col == 4'(COLS - 1) && c.ss == 1;

  // Output beats being packed
  logic [31:0] ybeat [BANKS][COLS];

  // Write FIFO and the write channel: an entry is a group, one beat per vector
  typedef struct packed { logic [31:0] addr; logic [63:0] strb; axi_data_t [BANKS-1:0] data; } wbeat_t;
  logic [1:0]  wv;                      // the head entry's next vector to write
  logic [31:0] wv_off;                  // ... times y_stride
  wbeat_t wf [WFD];
  logic [$clog2(WFD)-1:0] wf_h, wf_t;
  logic [31:0] n_aw, n_b;
  wire wf_push = s3_v && s3_j == 4'(COLS - 1);
  wire aw_fire = axi_req.aw.valid && axi_resp.aw_ready && axi_resp.w_ready;
  wire wf_pop  = aw_fire && 3'(wv) + 3'd1 == c.n;
  wire b_fire  = axi_resp.b.valid;

  always_comb begin
    axi_req = '0;
    axi_req.ar.valid = i_read && credit;
    axi_req.ar.addr  = read_addr(ip, c);
    axi_req.ar.size  = 3'd6;
    axi_req.aw.valid = wf_n != 0;
    axi_req.aw.addr  = wf[wf_h].addr + wv_off;
    axi_req.aw.size  = 3'd6;
    axi_req.w.valid  = axi_req.aw.valid;
    axi_req.w.data   = wf[wf_h].data[wv];
    axi_req.w.strb   = wf[wf_h].strb;
    axi_req.w.last   = 1'b1;
    axi_req.r_ready  = 1'b1;            // room was reserved when the read was sent
    axi_req.b_ready  = 1'b1;
  end
  wire ar_fire = axi_req.ar.valid && axi_resp.ar_ready;

  // Finished: walked to the end, nothing in the rescale or write path
  assign done = busy && dp.ph == P_END && !s1_v && !s2_v && !s3_v && wf_n == 0 && n_b == n_aw;

  always_ff @(posedge clk) begin
    if (rst) begin
      busy <= 1'b0;
      rd_out <= '0;  rdf_n <= '0;  rdf_h <= '0;  rdf_t <= '0;
      sf_h <= '0;  sf_t <= '0;  sf_n <= '0;
      wf_h <= '0;  wf_t <= '0;  wf_n <= '0;
      n_aw <= '0;  n_b <= '0;  wv <= '0;  wv_off <= '0;
      s1_v <= 1'b0;  s2_v <= 1'b0;  s3_v <= 1'b0;
      prev_fresh <= 1'b0;
      for (int j = 0; j < COLS; j++) col_tag[j] <= '0;
    end else begin
      // Command
      if (cmd_valid && cmd_ready) begin
        // A bad command walks nothing: done next cycle, so nothing waits forever
        busy <= 1'b1;
        ip.ph <= P_END;
        dp.ph <= P_END;
        n_aw <= '0;  n_b <= '0;
        if (ok) begin
          c <= '{w: cmd[2], ws: cmd[3], rows: cmd[4], cols: cmd[5], x: cmd[6], rm: cmd[7],
                 re: cmd[8], ss: c_ss, vm: cmd[10], ve: cmd[11], y: cmd[12],
                 xs: cmd[13], ys: cmd[14], n: c_n[2:0],
                 nb: (cmd[5] + 63) >> 6, ng: (cmd[4] + 15) >> 4};
          ip <= first_pos();
          dp <= first_pos();
          n_aw <= '0;  n_b <= '0;
          prev_fresh <= 1'b0;
          for (int j = 0; j < COLS; j++) col_tag[j] <= '0;
        end
      end else if (done) begin
        busy <= 1'b0;
      end

      // Issue
      if (i_live && (!i_read || credit && axi_resp.ar_ready)) ip <= next_pos(ip, c);

      // Read data
      if (r_fire) begin
        rdf[rdf_t] <= axi_resp.r.data;
        rdf_t <= rdf_t + 1'b1;
      end
      if (pop_rd) rdf_h <= rdf_h + 1'b1;
      rd_out <= rd_out + (RDW+1)'(ar_fire) - (RDW+1)'(r_fire);
      rdf_n  <= rdf_n + (RDW+1)'(r_fire) - (RDW+1)'(pop_rd);

      // Dispatch
      if (d_go) begin
        dp <= next_pos(dp, c);
        case (dp.ph)
          P_X:   for (int k = 0; k < 64; k++)
                   if ({dp.n[25:0], 6'(k)} < MAX_COLS)
                     xbuf[dp.t][{dp.n[25:0], 6'(k)}] <= rd_head[8 * k +: 8];
          P_VM:  v_m[dp.t] <= rd_head[32 * vm_w +: 32];
          P_VE:  v_e[dp.t] <= rd_head[32 * ve_w +: 32];
          P_SM0: k_m <= rd_head[32 * c.rm[5:2] +: 32];
          P_SE0: k_e <= rd_head[32 * c.re[5:2] +: 32];
          P_GSM: for (int j = 0; j < COLS; j++) m_beat[j] <= rd_head[32 * j +: 32];
          P_GSE: for (int j = 0; j < COLS; j++) begin
                   sf_m[sf_t][j] <= m_beat[j];
                   sf_e[sf_t][j] <= rd_head[32 * j +: 32];
                 end
          default: ;
        endcase
      end
      if (d_go && dp.ph == P_GSE) sf_t <= sf_t + 1'b1;
      if (sf_pop) sf_h <= sf_h + 1'b1;
      sf_n <= sf_n + ($clog2(SFD)+1)'(d_go && dp.ph == P_GSE) - ($clog2(SFD)+1)'(sf_pop);

      // Array step
      if (adv) begin
        for (int j = 0; j < COLS; j++) begin
          for (int v = 0; v < BANKS; v++)
            if (3'(v) < c.n)
              for (int i = 0; i < ROWS; i++) begin
                automatic logic signed [15:0] prod = $signed(wreg[j][16 * i]) * xreg[v][i][j];
                acc[v][i][j] <= ((prev_fresh && prev_col == 4'(j)) ? 32'sd0 : acc[v][i][j]) + 32'(prod);
              end
          if (4'(j) == ld_col)
            for (int k = 0; k < 64; k++) wreg[j][k] <= ld_zero ? 8'd0 : rd_head[8 * k +: 8];
          else
            for (int k = 0; k < 64; k++) wreg[j][k] <= (k % 16 == 15) ? 8'd0 : wreg[j][k + 1];
        end
        for (int v = 0; v < BANKS; v++)
          if (3'(v) < c.n)
            for (int i = 0; i < ROWS; i++) begin
              xreg[v][i][0] <= xin[v][i];
              for (int j = 1; j < COLS; j++) xreg[v][i][j] <= xreg[v][i][j - 1];
            end
        prev_fresh <= ld_fresh;
        prev_col   <= ld_col;
        if (ld_fresh) begin
          prev_tag        <= col_tag[ld_col];
          col_tag[ld_col] <= ld_tag;
        end
      end

      // Rescale: t = sat32(rs(acc * m, e - 16)); y = sat32(rs(t * vm, ve))
      s1_v <= cap_v;
      if (cap_v) begin
        s1_j  <= prev_col;
        s1_g  <= prev_tag.g;
        for (int v = 0; v < BANKS; v++)
          if (3'(v) < c.n) s1_p[v] <= 64'(cap_sum[v]) * 64'($signed(row_m));
        s1_sh <= 6'(row_e - 32'd16);
      end
      s2_v <= s1_v;
      if (s1_v) begin
        s2_j <= s1_j;
        s2_g <= s1_g;
        for (int v = 0; v < BANKS; v++)
          if (3'(v) < c.n) s2_p[v] <= 64'(sat32(rs(s1_p[v], s1_sh))) * 64'($signed(v_m[v]));
      end
      s3_v <= s2_v;
      if (s2_v) begin
        s3_j <= s2_j;
        s3_g <= s2_g;
        for (int v = 0; v < BANKS; v++)
          if (3'(v) < c.n) s3_y[v] <= sat32(rs(s2_p[v], 6'(v_e[v])));
      end
      if (s3_v)
        for (int v = 0; v < BANKS; v++)
          if (3'(v) < c.n) ybeat[v][s3_j] <= s3_y[v];

      // Write: one beat per group and vector, rows past the end masked
      if (wf_push) begin
        automatic wbeat_t wb;
        wb.addr = c.y + {s3_g[25:0], 6'b0};
        for (int j = 0; j < COLS; j++) begin
          for (int v = 0; v < BANKS; v++)
            wb.data[v][32 * j +: 32] = (j == COLS - 1) ? s3_y[v] : ybeat[v][j];
          wb.strb[4 * j +: 4]   = ({s3_g[27:0], 4'(j)} < c.rows) ? 4'hF : 4'h0;
        end
        wf[wf_t] <= wb;
        wf_t <= wf_t + 1'b1;
      end
      if (aw_fire) begin
        n_aw   <= n_aw + 1;
        wv     <= wf_pop ? 2'd0 : wv + 2'd1;
        wv_off <= wf_pop ? 32'd0 : wv_off + c.ys;
      end
      if (wf_pop) wf_h <= wf_h + 1'b1;
      if (b_fire) n_b <= n_b + 1;
      wf_n <= wf_n + ($clog2(WFD)+1)'(wf_push) - ($clog2(WFD)+1)'(wf_pop);
    end
  end

endmodule
