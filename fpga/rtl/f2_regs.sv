// f2_regs.sv
// The host's registers (f2_pkg) behind the shell's OCL port (AXI-Lite, BAR0).
// Reads change nothing; an event is dropped by a write to EV_POP.

module f2_regs
  import f2_pkg::*;
(
  input  logic        clk,              // 250 MHz
  input  logic        rst,

  input  logic        awvalid,
  output logic        awready,
  input  logic [31:0] awaddr,
  input  logic        wvalid,
  output logic        wready,
  input  logic [31:0] wdata,
  output logic        bvalid,
  input  logic        bready,
  input  logic        arvalid,
  output logic        arready,
  input  logic [31:0] araddr,
  output logic        rvalid,
  input  logic        rready,
  output logic [31:0] rdata,

  output logic        run,
  output logic        slow,
  output logic              clr_start,
  output logic [ADDR_W-1:6] clr_line,
  output logic [31:0]       clr_n,
  input  logic              clr_busy,
  input  logic        ddr_ready,
  input  logic        locked,
  input  logic        soc_busy,
  input  logic        soc_halt,
  input  logic        ev_lost,
  input  logic        soc_tick,         // changes every 1024 SoC cycles
  input  logic        rd_err,           // a SoC read came back with an error
  input  logic [31:0] exit_code,

  input  logic        ev_valid,
  output logic        ev_ready,
  input  event_t      ev
);

  logic [31:0] ticks, refs, errs;
  logic [9:0]  div;
  logic        tick_q;

  wire wr = awvalid && wvalid && !bvalid && !rst;
  assign awready = wr;
  assign wready  = wr;
  assign arready = !rvalid && !rst;

  always_ff @(posedge clk) begin
    if (rst) begin
      bvalid   <= 1'b0;
      rvalid   <= 1'b0;
      run      <= 1'b0;
      slow     <= 1'b0;
      ev_ready <= 1'b0;
      clr_start <= 1'b0;
      ticks    <= '0;
      refs     <= '0;
      errs     <= '0;
      div      <= '0;
      tick_q   <= 1'b0;
    end else begin
      if (bready) bvalid <= 1'b0;
      ev_ready  <= 1'b0;
      clr_start <= 1'b0;
      if (wr) begin
        bvalid <= 1'b1;
        case (awaddr[7:0])
          R_CTRL:   {slow, run} <= wdata[1:0];
          R_EV_POP: ev_ready <= 1'b1;   // one cycle: drops one event
          R_CLR_LINE: clr_line <= wdata[ADDR_W-7:0];
          R_CLR_N: begin
            clr_n     <= wdata;
            clr_start <= 1'b1;
          end
          default:  ;
        endcase
      end

      if (rready) rvalid <= 1'b0;
      if (arvalid && arready) begin
        rvalid <= 1'b1;
        case (araddr[7:0])
          R_ID:       rdata <= ID_VALUE;
          R_CTRL:     rdata <= {30'b0, slow, run};
          R_STATUS:   rdata <= {26'b0, clr_busy || clr_start, ev_lost, soc_busy, soc_halt, locked, ddr_ready};
          R_EXIT:     rdata <= exit_code;
          R_EV_VALUE: rdata <= ev.value;
          R_EV_INFO:  rdata <= {ev_valid && !ev_ready, ev.mark, 14'b0, ev.cycle[47:32]};
          R_EV_CYCLE: rdata <= ev.cycle[31:0];
          R_TICK_SOC: rdata <= ticks;
          R_TICK_REF: rdata <= refs;
          R_RD_ERR:   rdata <= errs;
          default:    rdata <= '0;
        endcase
      end

      div <= div + 1'b1;
      if (&div) refs <= refs + 1'b1;
      tick_q <= soc_tick;
      if (soc_tick != tick_q) ticks <= ticks + 1'b1;
      if (!run)        errs <= '0;
      else if (rd_err) errs <= errs + 1'b1;
    end
  end

endmodule
