// copy_engine.sv
// A small DMA unit: copies memory to memory on command. It exists to test the
// command interface and the ordering rules before the NPU and VPU, and its
// front (cmd_queue) is theirs too.
//
// Command COPY (opcode 1, 5 words): header, wait count, src, dst, bytes.
// src, dst and bytes must be multiples of 64 (one bus beat); otherwise the
// command does nothing, sets STATUS bit 0, and still counts as done.
//
// Reads go out ahead (up to BUF beats, the buffer it holds them in); each
// beat read is written; DONE advances only when every write of the command
// is acknowledged, so a CPU that sees the count also sees the data.

module copy_engine
  import soc_pkg::*;
#(
  parameter int BUF = 8                 // beats read ahead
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

  localparam logic [7:0] OP_COPY = 8'd1;
  localparam int BW = $clog2(BUF);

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

  // Current command
  logic        busy;
  logic [31:0] src, dst;
  logic [25:0] beats;                   // in the command
  logic [25:0] n_rd, n_wr, n_b;         // reads sent, writes sent, writes acknowledged

  wire ok = cmd[0][7:0] == OP_COPY && cmd[2][5:0] == 0 && cmd[3][5:0] == 0 && cmd[4][5:0] == 0 &&
            cmd[4][31:6] != 0;
  assign cmd_ready = !busy;

  // Read data waiting to be written
  axi_data_t       buf_q [BUF];
  logic [BW-1:0]   b_head, b_tail;
  logic [BW:0]     b_count;
  logic [BW:0]     in_flight;           // reads sent, not answered

  always_comb begin
    axi_req = '0;
    axi_req.ar.valid = busy && n_rd != beats && b_count + in_flight < (BW+1)'(BUF);
    axi_req.ar.addr  = src + {n_rd, 6'b0};
    axi_req.ar.size  = 3'd6;
    axi_req.aw.valid = busy && b_count != 0;
    axi_req.aw.addr  = dst + {n_wr, 6'b0};
    axi_req.aw.size  = 3'd6;
    axi_req.w.valid  = axi_req.aw.valid;
    axi_req.w.data   = buf_q[b_head];
    axi_req.w.strb   = '1;
    axi_req.w.last   = 1'b1;
    axi_req.r_ready  = 1'b1;            // room was reserved when the read was sent
    axi_req.b_ready  = 1'b1;
  end

  wire ar_fire = axi_req.ar.valid && axi_resp.ar_ready;
  wire aw_fire = axi_req.aw.valid && axi_resp.aw_ready && axi_resp.w_ready;
  wire r_fire  = axi_resp.r.valid;
  wire b_fire  = axi_resp.b.valid;

  assign done  = busy && n_b == beats;
  assign error = (cmd_valid && cmd_ready && !ok) ? 8'h01 : 8'h00;

  always_ff @(posedge clk) begin
    if (rst) begin
      busy <= 1'b0;
      n_rd <= '0;  n_wr <= '0;  n_b <= '0;  beats <= '0;
      b_head <= '0;  b_tail <= '0;  b_count <= '0;  in_flight <= '0;
    end else begin
      if (cmd_valid && cmd_ready) begin
        // A bad command still completes (done next cycle) so nothing waits forever
        busy  <= 1'b1;
        src   <= cmd[2];
        dst   <= cmd[3];
        beats <= ok ? cmd[4][31:6] : '0;
        n_rd  <= '0;  n_wr <= '0;  n_b <= '0;
      end else if (done) begin
        busy <= 1'b0;
      end
      if (ar_fire) n_rd <= n_rd + 1;
      if (aw_fire) n_wr <= n_wr + 1;
      if (b_fire)  n_b  <= n_b + 1;
      if (r_fire) begin
        buf_q[b_tail] <= axi_resp.r.data;
        b_tail <= b_tail + 1'b1;
      end
      if (aw_fire) b_head <= b_head + 1'b1;
      b_count   <= b_count + (BW+1)'(r_fire) - (BW+1)'(aw_fire);
      in_flight <= in_flight + (BW+1)'(ar_fire) - (BW+1)'(r_fire);
    end
  end

endmodule
