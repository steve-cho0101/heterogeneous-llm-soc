// f2_mem.sv
// The host (PCIS, bursts) and the SoC (single beats) onto one DDR port. Both
// become single 64-byte beats, granted round robin.
//   - The host's beats all have one id, so they are answered in order: a small
//     FIFO says where each burst ends.
//   - The SoC's ids (0..255) pass through.
//   - Clear: writes whole lines of zeros. DDR has ECC: a line must be written
//     whole before the host's (8-byte) or the SoC's writes change parts of it.
//     Its beats go as host beats that end no burst; the host waits meanwhile.
// With soc_off (SoC in reset) its answers are dropped; soc_busy falls when none
// is left.

module f2_mem
  import f2_pkg::*;
#(
  parameter int HOST_BEATS = 64         // host beats in flight, each way (a power of two)
)(
  input  logic          clk,
  input  logic          rst,
  input  logic          ddr_ready,
  input  logic          soc_off,
  output logic          soc_busy,

  input  logic              clr_start,
  input  logic [ADDR_W-1:6] clr_line,
  input  logic [31:0]       clr_n,
  output logic              clr_busy,

  // Host: AXI4, INCR, 64 bytes per beat
  input  logic          h_awvalid,
  output logic          h_awready,
  input  logic [15:0]   h_awid,
  input  logic [63:0]   h_awaddr,
  input  logic          h_wvalid,
  output logic          h_wready,
  input  logic [511:0]  h_wdata,
  input  logic [63:0]   h_wstrb,
  input  logic          h_wlast,
  output logic          h_bvalid,
  input  logic          h_bready,
  output logic [15:0]   h_bid,
  output logic [1:0]    h_bresp,
  input  logic          h_arvalid,
  output logic          h_arready,
  input  logic [15:0]   h_arid,
  input  logic [63:0]   h_araddr,
  input  logic [7:0]    h_arlen,
  output logic          h_rvalid,
  input  logic          h_rready,
  output logic [15:0]   h_rid,
  output logic [511:0]  h_rdata,
  output logic [1:0]    h_rresp,
  output logic          h_rlast,

  // SoC
  input  logic          s_wr_valid,
  output logic          s_wr_ready,
  input  wr_t           s_wr,
  input  logic          s_rd_valid,
  output logic          s_rd_ready,
  input  rd_t           s_rd,
  output logic          s_ack_valid,
  input  logic          s_ack_ready,
  output ack_t          s_ack,
  output logic          s_rsp_valid,
  input  logic          s_rsp_ready,
  output rsp_t          s_rsp,

  // DDR: AXI4, single beats
  output logic          d_awvalid,
  input  logic          d_awready,
  output logic          d_wvalid,
  input  logic          d_wready,
  output wr_t           d_wr,           // address and id (AW), data and strobes (W)
  output logic          d_arvalid,
  input  logic          d_arready,
  output rd_t           d_rd,
  input  logic          d_bvalid,
  output logic          d_bready,
  input  ack_t          d_ack,
  input  logic          d_rvalid,
  output logic          d_rready,
  input  rsp_t          d_rsp
);

  localparam int A = $clog2(HOST_BEATS);
  localparam logic [15:0] HOST_ID = 16'(1 << HOST_ID_BIT);

  typedef struct packed {
    logic        last;
    logic [15:0] id;
  } meta_t;

  // --------------------------------------------------------------------------
  // Host bursts to beats
  // --------------------------------------------------------------------------
  logic              hw_act, hr_act;    // a burst is open
  logic              clr_act;
  logic [31:0]       clr_left;
  logic [15:0]       hw_id,  hr_id;
  logic [ADDR_W-1:6] hw_line, hr_line;
  logic [7:0]        hr_left;

  meta_t      wm [HOST_BEATS], rm [HOST_BEATS];
  logic [A:0] wm_w, wm_r, rm_w, rm_r;
  wire  wm_full = wm_w - wm_r == (A+1)'(HOST_BEATS);
  wire  rm_full = rm_w - rm_r == (A+1)'(HOST_BEATS);
  meta_t wm_head, rm_head;
  assign wm_head = wm[wm_r[A-1:0]];
  assign rm_head = rm[rm_r[A-1:0]];

  wire hw_req = (clr_act || (hw_act && h_wvalid)) && !wm_full;
  wire hr_req = hr_act && !rm_full;
  logic hw_take, hr_take;

  assign h_awready = !hw_act && !clr_act;
  assign h_arready = !hr_act;
  assign h_wready  = hw_take && !clr_act;
  assign clr_busy  = clr_act || wm_w != wm_r;

  always_ff @(posedge clk) begin
    if (h_awvalid && h_awready) begin
      hw_act  <= 1'b1;
      hw_id   <= h_awid;
      hw_line <= h_awaddr[ADDR_W-1:6];
    end else if (clr_start && !hw_act && !clr_act) begin
      clr_act  <= clr_n != 0;
      clr_left <= clr_n - 1'b1;
      hw_line  <= clr_line;
    end else if (hw_take) begin
      if (clr_act) begin
        clr_act  <= clr_left != 0;
        clr_left <= clr_left - 1'b1;
      end else begin
        hw_act <= !h_wlast;
      end
      hw_line <= hw_line + 1'b1;
    end
    if (h_arvalid && h_arready) begin
      hr_act  <= 1'b1;
      hr_id   <= h_arid;
      hr_line <= h_araddr[ADDR_W-1:6];
      hr_left <= h_arlen;
    end else if (hr_take) begin
      hr_act  <= hr_left != 0;
      hr_line <= hr_line + 1'b1;
      hr_left <= hr_left - 1'b1;
    end
    if (hw_take) wm[wm_w[A-1:0]] <= '{last: h_wlast && !clr_act, id: hw_id};
    if (hr_take) rm[rm_w[A-1:0]] <= '{last: hr_left == 0, id: hr_id};
    if (rst) begin
      hw_act  <= 1'b0;
      hr_act  <= 1'b0;
      clr_act <= 1'b0;
      wm_w    <= '0;
      rm_w    <= '0;
    end else begin
      if (hw_take) wm_w <= wm_w + 1'b1;
      if (hr_take) rm_w <= rm_w + 1'b1;
    end
  end

  // --------------------------------------------------------------------------
  // Requests
  // --------------------------------------------------------------------------
  logic wr_soc, rd_soc;                 // the SoC goes first this time
  wire  wr_free = ddr_ready && (!d_awvalid || d_awready) && (!d_wvalid || d_wready);
  wire  rd_free = ddr_ready && (!d_arvalid || d_arready);
  wire  sw_req  = s_wr_valid && !soc_off;
  wire  sr_req  = s_rd_valid && !soc_off;

  assign s_wr_ready = wr_free && !soc_off && (wr_soc || !hw_req);
  assign s_rd_ready = rd_free && !soc_off && (rd_soc || !hr_req);
  assign hw_take    = wr_free && hw_req && !(sw_req && wr_soc);
  assign hr_take    = rd_free && hr_req && !(sr_req && rd_soc);
  wire   sw_take    = s_wr_valid && s_wr_ready;
  wire   sr_take    = s_rd_valid && s_rd_ready;

  always_ff @(posedge clk) begin
    if (wr_free) d_wr <= sw_take ? s_wr :
                         clr_act ? '{line: hw_line, id: HOST_ID, data: '0, strb: '1} :
                                   '{line: hw_line, id: HOST_ID, data: h_wdata, strb: h_wstrb};
    if (rd_free) d_rd <= sr_take ? s_rd : '{line: hr_line, id: HOST_ID};
    if (rst) begin
      d_awvalid <= 1'b0;
      d_wvalid  <= 1'b0;
      d_arvalid <= 1'b0;
      wr_soc    <= 1'b0;
      rd_soc    <= 1'b0;
    end else begin
      if (d_awready) d_awvalid <= 1'b0;
      if (d_wready)  d_wvalid  <= 1'b0;
      if (d_arready) d_arvalid <= 1'b0;
      if (sw_take || hw_take) begin
        d_awvalid <= 1'b1;
        d_wvalid  <= 1'b1;
        wr_soc    <= hw_take;
      end
      if (sr_take || hr_take) begin
        d_arvalid <= 1'b1;
        rd_soc    <= hr_take;
      end
    end
  end

  // --------------------------------------------------------------------------
  // Answers
  // --------------------------------------------------------------------------
  wire b_host = d_ack.id[HOST_ID_BIT];
  wire r_host = d_rsp.id[HOST_ID_BIT];

  assign h_bvalid = d_bvalid && b_host && wm_head.last;
  assign h_bid    = wm_head.id;
  assign h_bresp  = d_ack.resp;
  assign h_rvalid = d_rvalid && r_host;
  assign h_rid    = rm_head.id;
  assign h_rlast  = rm_head.last;
  assign h_rdata  = d_rsp.data;
  assign h_rresp  = d_rsp.resp;

  assign s_ack_valid = d_bvalid && !b_host && !soc_off;
  assign s_ack       = d_ack;
  assign s_rsp_valid = d_rvalid && !r_host && !soc_off;
  assign s_rsp       = d_rsp;

  assign d_bready = b_host ? (h_bready || !wm_head.last) : (s_ack_ready || soc_off);
  assign d_rready = r_host ? h_rready : (s_rsp_ready || soc_off);

  logic [9:0] in_flight;                // the SoC's reads and writes
  assign soc_busy = in_flight != 0;

  always_ff @(posedge clk) begin
    if (rst) begin
      wm_r      <= '0;
      rm_r      <= '0;
      in_flight <= '0;
    end else begin
      if (d_bvalid && d_bready && b_host) wm_r <= wm_r + 1'b1;
      if (d_rvalid && d_rready && r_host) rm_r <= rm_r + 1'b1;
      in_flight <= in_flight + 10'(sw_take) + 10'(sr_take)
                   - 10'(d_bvalid && d_bready && !b_host) - 10'(d_rvalid && d_rready && !r_host);
    end
  end

endmodule
