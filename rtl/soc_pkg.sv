// soc_pkg.sv
// SoC-level types: the AXI4 bus between the core's bridges (and later the NPU
// and VPU) and memory.
//
// Simplifications, true of every master and slave in this SoC:
//   - one AXI type for all ports, 512-bit data (the F2 DDR port's width)
//   - masters put their own id in the low MID_W bits; the arbiter puts the
//     master's index above them
//   - single-beat transfers (len = 0) so far; a narrow transfer uses the byte
//     lanes of its address, as AXI requires
//   - AW and W are presented together and accepted together (aw_ready ==
//     w_ready): a write is one handshake

package soc_pkg;

  localparam int AXI_ADDR_W = 32;
  localparam int AXI_DATA_W = 512;
  localparam int AXI_STRB_W = AXI_DATA_W / 8;
  localparam int AXI_ID_W   = 8;
  localparam int MIDX_W     = 3;                   // master index: up to 8 masters
  localparam int MID_W      = AXI_ID_W - MIDX_W;   // a master's own id bits
  localparam int BEAT_OFF_W = $clog2(AXI_STRB_W);  // byte offset within a beat

  typedef logic [AXI_ID_W-1:0]   axi_id_t;
  typedef logic [AXI_DATA_W-1:0] axi_data_t;
  typedef logic [AXI_STRB_W-1:0] axi_strb_t;

  // AW and AR
  typedef struct packed {
    logic                  valid;
    axi_id_t               id;
    logic [AXI_ADDR_W-1:0] addr;
    logic [7:0]            len;    // beats - 1
    logic [2:0]            size;   // log2(bytes per beat)
  } axi_ax_t;

  typedef struct packed {
    logic      valid;
    axi_data_t data;
    axi_strb_t strb;
    logic      last;
  } axi_w_t;

  typedef struct packed {
    logic    valid;
    axi_id_t id;
    logic [1:0] resp;
  } axi_b_t;

  typedef struct packed {
    logic      valid;
    axi_id_t   id;
    axi_data_t data;
    logic [1:0] resp;
    logic      last;
  } axi_r_t;

  // Master -> slave, and slave -> master
  typedef struct packed {
    axi_ax_t aw;
    axi_w_t  w;
    logic    b_ready;
    axi_ax_t ar;
    logic    r_ready;
  } axi_req_t;

  typedef struct packed {
    logic   aw_ready;
    logic   w_ready;
    axi_b_t b;
    logic   ar_ready;
    axi_r_t r;
  } axi_resp_t;

endpackage
