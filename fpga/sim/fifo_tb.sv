// fifo_tb.sv
// async_fifo and skid alone: random traffic with phases that fill and empty
// them, unrelated clocks. Every word must come out once, in order.

module fifo_tb #(
  parameter real WR_NS = 4.0,
  parameter real RD_NS = 20.0,
  parameter int  WORDS = 200000
);
  timeunit 1ns; timeprecision 1ps;

  logic wclk, rclk, wrst, rrst;
  initial begin wclk = 0; #0.3; forever #(WR_NS / 2.0) wclk = ~wclk; end
  initial begin rclk = 0; #0.7; forever #(RD_NS / 2.0) rclk = ~rclk; end

  logic        wv, wr, fv, fr, sv, sr;
  logic [31:0] wd, fd, sd, want;
  int          p_w, p_r;               // chance of valid and ready, percent
  int          fulls, empties;

  async_fifo #(.W(32), .DEPTH(16)) u_fifo (
    .wr_clk(wclk), .wr_rst(wrst), .wr_valid(wv), .wr_ready(wr), .wr_data(wd),
    .rd_clk(rclk), .rd_rst(rrst), .rd_valid(fv), .rd_ready(fr), .rd_data(fd));

  skid #(.W(32), .STAGES(3)) u_skid (
    .clk(rclk), .rst(rrst), .in_valid(fv), .in_ready(fr), .in_data(fd),
    .out_valid(sv), .out_ready(sr), .out_data(sd));

  initial begin
    wrst = 1'b1;
    rrst = 1'b1;
    #500;
    @(posedge wclk) wrst <= 1'b0;
    @(posedge rclk) rrst <= 1'b0;
  end

  always begin                          // a new mix every microsecond
    p_w = 100 - $urandom_range(9, 0) * 11;
    p_r = 100 - $urandom_range(9, 0) * 11;
    #1000;
  end

  always @(posedge wclk) begin
    if (wrst) begin
      wv <= 1'b0;
      wd <= '0;
    end else begin
      if (wv && !wr) fulls <= fulls + 1;
      if (wv && wr) wd <= wd + 1;
      if (!wv || wr) wv <= $urandom_range(99, 0) < p_w;
    end
  end

  always @(posedge rclk) begin
    if (rrst) begin
      sr   <= 1'b0;
      want <= '0;
    end else begin
      sr <= $urandom_range(99, 0) < p_r;
      if (!sv) empties <= empties + 1;
      if (sv && sr) begin
        if (sd != want) $fatal(1, "word %0d came out as %0d", want, sd);
        want <= want + 1;
        if (want == WORDS) begin
          if (fulls < 100 || empties < 100) $fatal(1, "never full (%0d) or never empty (%0d)", fulls, empties);
          $display("ok: %0d words, writer waited %0d cycles, reader %0d", want, fulls, empties);
          $finish;
        end
      end
    end
  end

endmodule
