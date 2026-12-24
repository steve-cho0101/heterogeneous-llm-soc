// async_fifo.sv
// FIFO between two clocks: gray-coded pointers, two-flop synchronizers, and a
// registered output. Reset both sides together, with no traffic; each side's
// reset must be synchronous to its clock. DEPTH is a power of two.

module async_fifo #(
  parameter int W     = 32,
  parameter int DEPTH = 16
)(
  input  logic         wr_clk,
  input  logic         wr_rst,
  input  logic         wr_valid,
  output logic         wr_ready,
  input  logic [W-1:0] wr_data,

  input  logic         rd_clk,
  input  logic         rd_rst,
  output logic         rd_valid,
  input  logic         rd_ready,
  output logic [W-1:0] rd_data
);

  localparam int A = $clog2(DEPTH);

  (* ram_style = "distributed" *) logic [W-1:0] mem [DEPTH];

  logic [A:0] wbin, wgray, rbin, rgray;
  (* ASYNC_REG = "TRUE" *) logic [A:0] rgray_w1, rgray_w2;   // read pointer, in wr_clk
  (* ASYNC_REG = "TRUE" *) logic [A:0] wgray_r1, wgray_r2;   // write pointer, in rd_clk

  function automatic logic [A:0] gray(logic [A:0] b);
    return b ^ (b >> 1);
  endfunction

  // Write side. Full: the pointers are DEPTH apart (top two gray bits differ)
  wire full = wgray == {~rgray_w2[A:A-1], rgray_w2[A-2:0]};
  wire push = wr_valid && wr_ready;
  assign wr_ready = !full && !wr_rst;

  always_ff @(posedge wr_clk) begin
    if (push) mem[wbin[A-1:0]] <= wr_data;
    if (wr_rst) begin
      wbin     <= '0;
      wgray    <= '0;
      rgray_w1 <= '0;
      rgray_w2 <= '0;
    end else begin
      if (push) begin
        wbin  <= wbin + 1'b1;
        wgray <= gray(wbin + 1'b1);
      end
      rgray_w1 <= rgray;
      rgray_w2 <= rgray_w1;
    end
  end

  // Read side
  wire pop = rgray != wgray_r2 && (!rd_valid || rd_ready);

  always_ff @(posedge rd_clk) begin
    if (pop) rd_data <= mem[rbin[A-1:0]];
    if (rd_rst) begin
      rbin     <= '0;
      rgray    <= '0;
      wgray_r1 <= '0;
      wgray_r2 <= '0;
      rd_valid <= 1'b0;
    end else begin
      if (pop) begin
        rbin  <= rbin + 1'b1;
        rgray <= gray(rbin + 1'b1);
      end
      if (pop)           rd_valid <= 1'b1;
      else if (rd_ready) rd_valid <= 1'b0;
      wgray_r1 <= wgray;
      wgray_r2 <= wgray_r1;
    end
  end

endmodule
