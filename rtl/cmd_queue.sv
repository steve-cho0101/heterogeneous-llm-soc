// cmd_queue.sv
// The front of every unit (copy engine now; NPU and VPU later): its MMIO
// registers, a command FIFO and the completion counter.
//
//   CMD (write)    pushes one word; a write to a full FIFO waits (ready low)
//   DONE (read)    commands the engine has finished, after its writes were
//                  acknowledged (the engine pulses `done` only then)
//   ACCEPTED       commands handed to the engine
//   STATUS         sticky error bits from the engine
//
// A command is the header, the wait count, then arguments (soc_pkg). It is
// handed to the engine when all its words are in the FIFO and the unit named
// in the header has a DONE count at least the wait count (compared modulo
// 2^32, so counters may wrap).

module cmd_queue
  import soc_pkg::*;
#(
  parameter int DEPTH = 64              // words
)(
  input  logic        clk,
  input  logic        rst,

  input  reg_req_t    reg_req,
  output reg_resp_t   reg_resp,

  input  logic [31:0] done_all [UNITS], // every unit's DONE, for the wait field
  output logic [31:0] done_count,       // this unit's DONE

  // To the engine
  output logic        cmd_valid,
  output logic [31:0] cmd [CMD_MAX_WORDS],
  input  logic        cmd_ready,        // taken this cycle
  input  logic        done,             // a command finished (its writes acknowledged)
  input  logic [7:0]  error             // sticky into STATUS
);

  localparam int AW = $clog2(DEPTH);

  logic [31:0] fifo [DEPTH];
  logic [AW-1:0] head, tail;
  logic [AW:0]   count;
  logic [31:0]   accepted;
  logic [7:0]    status;

  // Peek at the command at the head
  always_comb
    for (int i = 0; i < CMD_MAX_WORDS; i++) cmd[i] = fifo[head + AW'(i)];

  wire [3:0]        nwords_raw = cmd[0][15:12];
  wire [3:0]        nwords     = (nwords_raw < 4'd2) ? 4'd2 : nwords_raw;
  wire [UNIT_W-1:0] wait_unit  = cmd[0][10:8];
  wire [31:0]       wait_done  = done_all[$clog2(UNITS)'(wait_unit)];
  wire              waited     = wait_unit == 0 || int'(wait_unit) >= UNITS ||
                                 $signed(wait_done - cmd[1]) >= 0;
  assign cmd_valid = count >= (AW+1)'(nwords) && waited;

  // Registers
  wire push = reg_req.valid && reg_req.we && reg_req.addr == REG_CMD && count != (AW+1)'(DEPTH);
  wire pop  = cmd_valid && cmd_ready;

  always_comb begin
    reg_resp.ready = !(reg_req.valid && reg_req.we && reg_req.addr == REG_CMD) || push;
    case (reg_req.addr)
      REG_DONE:     reg_resp.rdata = done_count;
      REG_ACCEPTED: reg_resp.rdata = accepted;
      REG_STATUS:   reg_resp.rdata = {24'b0, status};
      default:      reg_resp.rdata = '0;
    endcase
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      head <= '0;  tail <= '0;  count <= '0;
      done_count <= '0;  accepted <= '0;  status <= '0;
    end else begin
      if (push) begin
        fifo[tail] <= reg_req.wdata;
        tail <= tail + 1'b1;
      end
      if (pop) begin
        head <= head + AW'(nwords);
        accepted <= accepted + 1;
      end
      count <= count + (AW+1)'(push) - (pop ? (AW+1)'(nwords) : '0);
      if (done) done_count <= done_count + 1;
      status <= status | error;
    end
  end

endmodule
