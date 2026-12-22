// mmio.sv
// The MMIO block: an AXI slave (single-beat, 32-bit registers, one access at
// a time) at MMIO_BASE. The first 4 KiB window is the system block; window k
// (k = 1 .. UNITS-1) is unit k's registers (cmd_queue).
//
// System registers
//   0x000 CONSOLE   W: low byte out (console_valid / console_byte)
//   0x004 MARK      W: marker out (mark_valid / mark_value): the testbench prints the cycle
//   0x008 ID        R: 0x534F_4331 ("SOC1")
//   0x010 CYCLE_LO  R: cycles since reset, low word
//   0x014 CYCLE_HI  R: high word (read HI, LO, HI again if it changed)
//
// Reads have no side effects and take their value READ_LAT cycles after the
// request is accepted (the ordering tests make this slow on purpose).

module mmio
  import soc_pkg::*;
#(
  parameter int READ_LAT = 2
)(
  input  logic      clk,
  input  logic      rst,

  input  axi_req_t  axi_req,
  output axi_resp_t axi_resp,

  output reg_req_t  unit_req  [UNITS],
  input  reg_resp_t unit_resp [UNITS],

  output logic      console_valid,
  output logic [7:0] console_byte,
  output logic      mark_valid,
  output logic [31:0] mark_value
);

  localparam logic [31:0] ID = 32'h534F_4331;

  logic [63:0] cycle;

  // Read: one at a time
  logic        rd_busy;
  logic [31:0] rd_addr;
  axi_id_t     rd_id;
  int          rd_wait;
  axi_r_t      r;

  // Write: one at a time; its B waits until taken
  axi_b_t      b;

  function automatic int window(logic [31:0] a);
    return int'(a[15:12]);
  endfunction

  function automatic logic [31:0] lane(axi_data_t d, logic [31:0] a);
    return d[32 * a[5:2] +: 32];
  endfunction

  // Unit register ports: the pending read, else the write on the bus
  wire [31:0] wdata = lane(axi_req.w.data, axi_req.aw.addr);
  wire        wr_in = axi_req.aw.valid && axi_req.w.valid && !b.valid;
  wire        wr_unit = wr_in && window(axi_req.aw.addr) != 0 && window(axi_req.aw.addr) < UNITS;
  logic       wr_ok;

  always_comb begin
    for (int k = 0; k < UNITS; k++) begin
      unit_req[k] = '0;
      if (rd_busy && window(rd_addr) == k) begin
        unit_req[k].valid = 1'b1;
        unit_req[k].addr  = rd_addr[11:0];
      end else if (wr_unit && window(axi_req.aw.addr) == k) begin
        unit_req[k].valid = 1'b1;
        unit_req[k].we    = 1'b1;
        unit_req[k].addr  = axi_req.aw.addr[11:0];
        unit_req[k].wdata = wdata;
      end
    end
    // A write to a unit is taken when the unit takes it (a full command FIFO waits)
    wr_ok = wr_in && (!wr_unit || (!rd_busy || window(rd_addr) != window(axi_req.aw.addr)) &&
                                  unit_resp[window(axi_req.aw.addr)].ready);
  end

  function automatic logic [31:0] read_value(logic [31:0] a);
    if (window(a) == 0)
      case (a[11:0])
        12'h008: return ID;
        12'h010: return cycle[31:0];
        12'h014: return cycle[63:32];
        default: return '0;
      endcase
    else if (window(a) < UNITS)
      return unit_resp[window(a)].rdata;
    return '0;
  endfunction

  always_comb begin
    axi_resp = '0;
    axi_resp.ar_ready = !rd_busy && !r.valid;
    axi_resp.aw_ready = wr_ok;
    axi_resp.w_ready  = wr_ok;
    axi_resp.r = r;
    axi_resp.b = b;
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      cycle   <= '0;
      rd_busy <= 1'b0;
      rd_wait <= 0;
      r <= '0;
      b <= '0;
      console_valid <= 1'b0;
      mark_valid    <= 1'b0;
    end else begin
      cycle <= cycle + 1;
      console_valid <= 1'b0;
      mark_valid    <= 1'b0;

      // Read: accept, wait READ_LAT cycles, then take the value
      if (axi_req.ar.valid && axi_resp.ar_ready) begin
        rd_busy <= 1'b1;
        rd_addr <= axi_req.ar.addr;
        rd_id   <= axi_req.ar.id;
        rd_wait <= READ_LAT - 1;
      end else if (rd_busy) begin
        if (rd_wait > 0) rd_wait <= rd_wait - 1;
        else begin
          rd_busy <= 1'b0;
          r <= '{valid: 1'b1, id: rd_id, data: {(AXI_DATA_W / 32){read_value(rd_addr)}}, resp: 2'b00, last: 1'b1};
        end
      end
      if (r.valid && axi_req.r_ready) r.valid <= 1'b0;

      // Write
      if (wr_ok) begin
        b <= '{valid: 1'b1, id: axi_req.aw.id, resp: 2'b00};
        if (window(axi_req.aw.addr) == 0) begin
          if (axi_req.aw.addr[11:0] == 12'h000) begin
            console_valid <= 1'b1;
            console_byte  <= wdata[7:0];
          end
          if (axi_req.aw.addr[11:0] == 12'h004) begin
            mark_valid <= 1'b1;
            mark_value <= wdata;
          end
        end
      end else if (b.valid && axi_req.b_ready) begin
        b.valid <= 1'b0;
      end
    end
  end

endmodule
