// f2_pkg.sv
// Types and registers of the FPGA wrapper (fpga/README.md).

package f2_pkg;

  localparam int ADDR_W = 36;           // DDR byte address (64 GiB)

  // One 64-byte beat to or from memory
  typedef struct packed {
    logic [ADDR_W-1:6] line;
    logic [15:0]       id;
  } rd_t;

  typedef struct packed {
    logic [ADDR_W-1:6] line;
    logic [15:0]       id;
    logic [511:0]      data;
    logic [63:0]       strb;
  } wr_t;

  typedef struct packed {
    logic [15:0]  id;
    logic [1:0]   resp;
    logic [511:0] data;
  } rsp_t;

  typedef struct packed {
    logic [15:0] id;
    logic [1:0]  resp;
  } ack_t;

  localparam int HOST_ID_BIT = 8;       // set in the id of the host's beats; the SoC uses 0..255

  // Something the program printed or marked (MMIO CONSOLE, MARK)
  typedef struct packed {
    logic        mark;                  // 0: a console byte
    logic [47:0] cycle;                 // SoC cycles since it started
    logic [31:0] value;
  } event_t;

  // Host registers (fpga/host/f2.h has the same list)
  localparam logic [7:0] R_ID       = 8'h00;   // R  "LLM1"
  localparam logic [7:0] R_CTRL     = 8'h04;   // RW [0] run (0: SoC in reset), [1] half clock (change it with run 0)
  localparam logic [7:0] R_STATUS   = 8'h08;   // R  see f2_regs
  localparam logic [7:0] R_EXIT     = 8'h0C;   // R  exit code, once halted
  localparam logic [7:0] R_EV_VALUE = 8'h10;   // R  oldest event
  localparam logic [7:0] R_EV_INFO  = 8'h14;   // R  [31] there is one, [30] mark, [15:0] cycle[47:32]
  localparam logic [7:0] R_EV_CYCLE = 8'h18;   // R  cycle[31:0]
  localparam logic [7:0] R_EV_POP   = 8'h1C;   // W  drop it
  localparam logic [7:0] R_TICK_SOC = 8'h20;   // R  SoC clock cycles / 1024
  localparam logic [7:0] R_TICK_REF = 8'h24;   // R  250 MHz cycles / 1024
  localparam logic [7:0] R_RD_ERR   = 8'h28;   // R  SoC reads answered with an error (ECC), since run

  localparam logic [7:0] R_CLR_LINE = 8'h2C;   // W  first 64-byte line to clear (address / 64)
  localparam logic [7:0] R_CLR_N    = 8'h30;   // W  clear this many lines; STATUS says when it is done

  localparam logic [31:0] ID_VALUE = 32'h314D_4C4C;

endpackage
