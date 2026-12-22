// soc_pkg.sv
// SoC-level types: the AXI4 bus between the masters (the core's bridges, the
// copy engine, NPU and VPU) and memory.
//
// Simplifications, true of every master and slave in this SoC:
//   - one AXI type for all ports, 512-bit data (the F2 DDR port's width)
//   - masters put their own id in the low MID_W bits; the arbiter puts the
//     master's index above them
//   - single-beat transfers (len = 0); a narrow transfer uses the byte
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

  // ---------------------------------------------------------------------------
  // Memory map (docs/spec.md); below RAM_BYTES is the cached RAM (core_pkg)
  // ---------------------------------------------------------------------------
  localparam logic [31:0] MMIO_BASE   = 32'h2000_0000;   // 64 KiB: system + one 4 KiB window per unit
  localparam logic [31:0] MMIO_END    = 32'h2001_0000;
  localparam logic [31:0] SHARED_BASE = 32'h4000_0000;   // DDR shared with the accelerators
  localparam logic [31:0] SHARED_END  = 32'h8000_0000;

  // Units: MMIO window MMIO_BASE + 0x1000 * index; index 0 is the system block
  localparam int UNITS     = 4;
  localparam int UNIT_NPU  = 1;
  localparam int UNIT_VPU  = 2;
  localparam int UNIT_COPY = 3;
  localparam int UNIT_W    = 3;     // index bits in a command header

  function automatic logic is_mmio(logic [31:0] a);
    return a >= MMIO_BASE && a < MMIO_END;
  endfunction

  function automatic logic is_shared(logic [31:0] a);
    return a >= SHARED_BASE && a < SHARED_END;
  endfunction

  // Register access from the MMIO block to a unit (32-bit registers)
  typedef struct packed {
    logic        valid;
    logic        we;
    logic [11:0] addr;     // byte offset in the unit's window
    logic [31:0] wdata;
  } reg_req_t;

  typedef struct packed {
    logic        ready;    // a write is taken this cycle (a read always is)
    logic [31:0] rdata;    // for a read: combinational
  } reg_resp_t;

  // Unit registers
  localparam logic [11:0] REG_CMD      = 12'h000;   // W: push a command word
  localparam logic [11:0] REG_DONE     = 12'h004;   // R: commands completed (wraps)
  localparam logic [11:0] REG_ACCEPTED = 12'h008;   // R: commands started
  localparam logic [11:0] REG_STATUS   = 12'h00C;   // R: sticky error bits

  // Command header (word 0); word 1 is the wait count; then the arguments
  //   [7:0]   opcode
  //   [10:8]  wait unit: start only when its DONE >= the wait count (0: no wait)
  //   [15:12] words in the command, header included (2..15)
  localparam int CMD_MAX_WORDS = 15;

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
