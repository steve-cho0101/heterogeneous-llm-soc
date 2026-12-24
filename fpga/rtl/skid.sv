// skid.sv
// STAGES register stages on a valid/ready channel. No path from an input to an
// output, in either direction: for the long wires between the FPGA's dies.

module skid #(
  parameter int W      = 32,
  parameter int STAGES = 1
)(
  input  logic         clk,
  input  logic         rst,
  input  logic         in_valid,
  output logic         in_ready,
  input  logic [W-1:0] in_data,
  output logic         out_valid,
  input  logic         out_ready,
  output logic [W-1:0] out_data
);

  logic         v [STAGES+1];
  logic         r [STAGES+1];
  logic [W-1:0] d [STAGES+1];

  assign v[0]           = in_valid;
  assign d[0]           = in_data;
  assign in_ready       = r[0];
  assign out_valid      = v[STAGES];
  assign out_data       = d[STAGES];
  assign r[STAGES]      = out_ready;

  for (genvar i = 0; i < STAGES; i++) begin : g
    logic         ov, sv, up;          // output and spare entry; up: out of reset
    logic [W-1:0] od, sd;

    assign r[i]   = up && !sv;
    assign v[i+1] = ov;
    assign d[i+1] = od;

    always_ff @(posedge clk) begin
      if (!sv) sd <= d[i];
      if (!ov || r[i+1]) od <= sv ? sd : d[i];
      if (rst) begin
        up <= 1'b0;
        ov <= 1'b0;
        sv <= 1'b0;
      end else begin
        up <= 1'b1;
        if (!ov || r[i+1]) begin
          ov <= sv || (v[i] && r[i]);
          sv <= 1'b0;
        end else if (v[i] && r[i]) begin
          sv <= 1'b1;
        end
      end
    end
  end

endmodule
