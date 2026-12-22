// uc_demux.sv
// The uncached path's address decode: MMIO range -> the MMIO block, shared
// range -> memory (through the arbiter), anything else -> an error responder
// (reads answer 0 with DECERR, writes are dropped and acknowledged).
//
// Answers from the three merge one per cycle (MMIO first, then memory, then
// error); the others wait. Reads from the core have distinct ids, so answers
// from different slaves may pass each other; writes are only counted.

module uc_demux
  import soc_pkg::*;
(
  input  logic      clk,
  input  logic      rst,

  input  axi_req_t  m_req,
  output axi_resp_t m_resp,

  output axi_req_t  mmio_req,
  input  axi_resp_t mmio_resp,
  output axi_req_t  mem_req,
  input  axi_resp_t mem_resp
);

  // Where a request goes: 0 MMIO, 1 memory, 2 error
  function automatic int dest(logic [31:0] a);
    return is_mmio(a) ? 0 : is_shared(a) ? 1 : 2;
  endfunction

  // Error responder: one read and one write answer at a time
  axi_r_t err_r;
  axi_b_t err_b;

  wire [1:0] ar_d = 2'(dest(m_req.ar.addr));
  wire [1:0] aw_d = 2'(dest(m_req.aw.addr));

  // Answers: MMIO, then memory, then error
  wire r_mmio = mmio_resp.r.valid;
  wire r_mem  = !r_mmio && mem_resp.r.valid;
  wire r_err  = !r_mmio && !r_mem && err_r.valid;
  wire b_mmio = mmio_resp.b.valid;
  wire b_mem  = !b_mmio && mem_resp.b.valid;
  wire b_err  = !b_mmio && !b_mem && err_b.valid;

  always_comb begin
    mmio_req = '0;
    mem_req  = '0;
    mmio_req.ar = m_req.ar;  mmio_req.ar.valid = m_req.ar.valid && ar_d == 0;
    mem_req.ar  = m_req.ar;  mem_req.ar.valid  = m_req.ar.valid && ar_d == 1;
    mmio_req.aw = m_req.aw;  mmio_req.aw.valid = m_req.aw.valid && aw_d == 0;
    mem_req.aw  = m_req.aw;  mem_req.aw.valid  = m_req.aw.valid && aw_d == 1;
    mmio_req.w  = m_req.w;   mmio_req.w.valid  = m_req.w.valid  && aw_d == 0;
    mem_req.w   = m_req.w;   mem_req.w.valid   = m_req.w.valid  && aw_d == 1;
    mmio_req.r_ready = m_req.r_ready && r_mmio;
    mem_req.r_ready  = m_req.r_ready && r_mem;
    mmio_req.b_ready = m_req.b_ready && b_mmio;
    mem_req.b_ready  = m_req.b_ready && b_mem;

    m_resp = '0;
    case (ar_d)
      2'd0:    m_resp.ar_ready = mmio_resp.ar_ready;
      2'd1:    m_resp.ar_ready = mem_resp.ar_ready;
      default: m_resp.ar_ready = !err_r.valid;
    endcase
    case (aw_d)
      2'd0:    begin m_resp.aw_ready = mmio_resp.aw_ready; m_resp.w_ready = mmio_resp.w_ready; end
      2'd1:    begin m_resp.aw_ready = mem_resp.aw_ready;  m_resp.w_ready = mem_resp.w_ready;  end
      default: begin m_resp.aw_ready = !err_b.valid;       m_resp.w_ready = !err_b.valid;       end
    endcase
    m_resp.r = r_mmio ? mmio_resp.r : r_mem ? mem_resp.r : err_r;
    m_resp.r.valid = r_mmio || r_mem || r_err;
    m_resp.b = b_mmio ? mmio_resp.b : b_mem ? mem_resp.b : err_b;
    m_resp.b.valid = b_mmio || b_mem || b_err;
  end

  always_ff @(posedge clk) begin
    if (rst) begin
      err_r <= '0;
      err_b <= '0;
    end else begin
      if (r_err && m_req.r_ready) err_r.valid <= 1'b0;
      if (m_req.ar.valid && ar_d == 2 && !err_r.valid)
        err_r <= '{valid: 1'b1, id: m_req.ar.id, data: '0, resp: 2'b11, last: 1'b1};
      if (b_err && m_req.b_ready) err_b.valid <= 1'b0;
      if (m_req.aw.valid && m_req.w.valid && aw_d == 2 && !err_b.valid)
        err_b <= '{valid: 1'b1, id: m_req.aw.id, resp: 2'b11};
    end
  end

endmodule
