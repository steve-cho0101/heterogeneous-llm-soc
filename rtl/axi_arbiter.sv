// axi_arbiter.sv
// N AXI masters onto one slave. AR and the write (AW + W, accepted together)
// are each granted round robin; the master's index goes in the top MIDX_W
// bits of the id, and R and B are routed back by it (and the index removed).

module axi_arbiter
  import soc_pkg::*;
#(
  parameter int N = 3
)(
  input  logic      clk,
  input  logic      rst,

  input  axi_req_t  m_req  [N],
  output axi_resp_t m_resp [N],

  output axi_req_t  s_req,
  input  axi_resp_t s_resp
);

  localparam int IW = (N > 1) ? $clog2(N) : 1;

  initial if (N > (1 << MIDX_W)) $fatal(1, "axi_arbiter: at most %0d masters", 1 << MIDX_W);

  logic [IW-1:0] ar_ptr, aw_ptr;     // first master to consider next
  logic [IW-1:0] ar_g, aw_g;         // granted this cycle
  logic          ar_any, aw_any;

  function automatic axi_id_t tag(axi_id_t id, int i);
    return {MIDX_W'(i), id[MID_W-1:0]};
  endfunction

  always_comb begin
    ar_any = 1'b0;  ar_g = ar_ptr;
    aw_any = 1'b0;  aw_g = aw_ptr;
    for (int k = 0; k < N; k++) begin
      automatic int i = (int'(ar_ptr) + k) % N;
      if (!ar_any && m_req[i].ar.valid) begin
        ar_any = 1'b1;
        ar_g   = IW'(i);
      end
    end
    for (int k = 0; k < N; k++) begin
      automatic int i = (int'(aw_ptr) + k) % N;
      if (!aw_any && m_req[i].aw.valid && m_req[i].w.valid) begin
        aw_any = 1'b1;
        aw_g   = IW'(i);
      end
    end

    s_req = '0;
    if (ar_any) begin
      s_req.ar    = m_req[ar_g].ar;
      s_req.ar.id = tag(m_req[ar_g].ar.id, int'(ar_g));
    end
    if (aw_any) begin
      s_req.aw    = m_req[aw_g].aw;
      s_req.aw.id = tag(m_req[aw_g].aw.id, int'(aw_g));
      s_req.w     = m_req[aw_g].w;
    end

    for (int i = 0; i < N; i++) begin
      m_resp[i]          = '0;
      m_resp[i].ar_ready = ar_any && ar_g == IW'(i) && s_resp.ar_ready;
      m_resp[i].aw_ready = aw_any && aw_g == IW'(i) && s_resp.aw_ready && s_resp.w_ready;
      m_resp[i].w_ready  = m_resp[i].aw_ready;
      m_resp[i].r        = s_resp.r;
      m_resp[i].r.id     = axi_id_t'(s_resp.r.id[MID_W-1:0]);
      m_resp[i].r.valid  = s_resp.r.valid && int'(s_resp.r.id[AXI_ID_W-1 -: MIDX_W]) == i;
      m_resp[i].b        = s_resp.b;
      m_resp[i].b.id     = axi_id_t'(s_resp.b.id[MID_W-1:0]);
      m_resp[i].b.valid  = s_resp.b.valid && int'(s_resp.b.id[AXI_ID_W-1 -: MIDX_W]) == i;
    end
    s_req.r_ready = 1'b0;
    s_req.b_ready = 1'b0;
    for (int i = 0; i < N; i++) begin
      if (int'(s_resp.r.id[AXI_ID_W-1 -: MIDX_W]) == i) s_req.r_ready = m_req[i].r_ready;
      if (int'(s_resp.b.id[AXI_ID_W-1 -: MIDX_W]) == i) s_req.b_ready = m_req[i].b_ready;
    end
  end

  // The pointer moves past the master just served
  function automatic logic [IW-1:0] next(logic [IW-1:0] g);
    return (int'(g) == N - 1) ? '0 : g + 1'b1;
  endfunction

  always_ff @(posedge clk) begin
    if (rst) begin
      ar_ptr <= '0;
      aw_ptr <= '0;
    end else begin
      if (ar_any && s_resp.ar_ready)                    ar_ptr <= next(ar_g);
      if (aw_any && s_resp.aw_ready && s_resp.w_ready)  aw_ptr <= next(aw_g);
    end
  end

endmodule
