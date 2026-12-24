// soc_clk.sv
// The SoC's clock from the shell's fixed 100 MHz: 1000 MHz / DIV (steps of
// 0.125), or half of it while slow is set. Lets a build that misses timing by
// less than half still run, without another build. Change slow only while the
// SoC is in reset.

module soc_clk #(
  parameter real DIV = 20.0             // 20.0: 50 MHz
)(
  input  logic clk_100,
  input  logic rst,
  input  logic slow,
  output logic clk,
  output logic locked
);

  logic fb, fast, half;

  MMCME4_BASE #(
    .CLKIN1_PERIOD    (10.0),
    .CLKFBOUT_MULT_F  (10.0),           // VCO: 1000 MHz
    .DIVCLK_DIVIDE    (1),
    .CLKOUT0_DIVIDE_F (DIV),
    .CLKOUT1_DIVIDE   (int'(2.0 * DIV)) // 2 x DIV must be a whole number, at most 128
  ) mmcm (
    .CLKIN1    (clk_100),
    .CLKFBIN   (fb),
    .CLKFBOUT  (fb),
    .CLKFBOUTB (),
    .CLKOUT0   (fast),
    .CLKOUT0B  (),
    .CLKOUT1   (half),
    .CLKOUT1B  (),
    .CLKOUT2   (),
    .CLKOUT2B  (),
    .CLKOUT3   (),
    .CLKOUT3B  (),
    .CLKOUT4   (),
    .CLKOUT5   (),
    .CLKOUT6   (),
    .LOCKED    (locked),
    .PWRDWN    (1'b0),
    .RST       (rst)
  );

  BUFGMUX mux (.O(clk), .I0(fast), .I1(half), .S(slow));

endmodule
