// Replaces module sram (rtl/sram.sv) for power: the VPU's buffers as SRAM macros
(* blackbox *) module sram_64x512 (input clk, input we, input [5:0] wa, input [511:0] wd, input [63:0] be,
  input re, input [5:0] ra, output [511:0] rd);
endmodule
module sram (clk, we, wa, wd, be, re, ra, rd);
	parameter signed [31:0] W = 512;
	parameter signed [31:0] D = 64;
	input wire clk;
	input wire we;
	input wire [$clog2(D) - 1:0] wa;
	input wire [W - 1:0] wd;
	input wire [(W / 8) - 1:0] be;
	input wire re;
	input wire [$clog2(D) - 1:0] ra;
	output wire [W - 1:0] rd;
	wire [5:0] wa6 = wa;
	wire [5:0] ra6 = ra;
	sram_64x512 u (.clk(clk), .we(we), .wa(wa6), .wd(wd), .be(be), .re(re), .ra(ra6), .rd(rd));
endmodule
