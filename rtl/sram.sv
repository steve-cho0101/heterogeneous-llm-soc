// sram.sv
// One write port (byte enables) and one synchronous read port: data the cycle
// after re, held until the next read. Synthesis maps it to SRAM.

module sram #(
  parameter int W = 512,                // bits per row (a multiple of 8)
  parameter int D = 64                  // rows
)(
  input  logic                 clk,
  input  logic                 we,
  input  logic [$clog2(D)-1:0] wa,
  input  logic [W-1:0]         wd,
  input  logic [W/8-1:0]       be,
  input  logic                 re,
  input  logic [$clog2(D)-1:0] ra,
  output logic [W-1:0]         rd
);

  logic [W-1:0] mem [D];

  always_ff @(posedge clk) begin
    if (we)
      for (int k = 0; k < W / 8; k++)
        if (be[k]) mem[wa][8 * k +: 8] <= wd[8 * k +: 8];
    if (re) rd <= mem[ra];
  end

endmodule
