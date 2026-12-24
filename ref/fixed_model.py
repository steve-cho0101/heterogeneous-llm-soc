"""The fixed-point forward pass: only fixed_ops, in the order the CPU will
issue them as NPU and VPU commands.

Per layer, for the token at `pos`:
  xb   = rmsnorm(x, rms_att)                       VPU
  xq   = quantize(xb)                              VPU
  q,k,v = matvec(Wq|Wk|Wv, xq)                     NPU
  q,k  = rope(q|k, pos)                            VPU
  kq,vq = quantize(k|v, per head) -> KV cache      VPU
  per head h:
    qq    = quantize(q_h)                          VPU
    s     = matvec(K_h[0..pos], qq)  (1/sqrt(hs) is in Wq)   NPU
    p     = softmax(s)                             VPU
    p'    = p * V scale[t]  (24 fractional bits)   VPU
    pq    = quantize(p')                           VPU
    att_h = matvec(V_h^T[.., 0..pos], pq)          NPU
  x   += matvec(Wo, quantize(att))                 NPU, VPU add
  xb   = rmsnorm(x, rms_ffn); xq = quantize(xb)
  x   += matvec(W2, quantize(silu(W1 xq) * (W3 xq)))    in blocks of at most 1024
With grouped-query attention, heads share K and V: head h uses kv_head(h).
Then logits = matvec(embedding, quantize(rmsnorm(x, rms_final))); argmax.
"""

import numpy as np

from . import fixed_ops as F
from .quantize import QMatrix, QModel, blocks

P_FRAC = 24                                   # fractional bits of p' (probabilities times V scales)
P_ROW = F.pair_from_float(2.0 ** -(P_FRAC - F.Q))   # V^T row scale: undoes the extra bits


class FixedModel:
    def __init__(self, qm: QModel):
        self.qm = qm
        self.cfg = c = qm.cfg
        nh = c.n_kv_heads
        # KV cache: int8 per (layer, pos, kv_dim), one scale pair per (layer, pos, head)
        self.k = np.zeros((c.n_layers, c.seq_len, c.kv_dim), np.int8)
        self.v = np.zeros((c.n_layers, c.seq_len, c.kv_dim), np.int8)
        self.k_m = np.zeros((c.n_layers, c.seq_len, nh), np.int64)
        self.k_e = np.zeros((c.n_layers, c.seq_len, nh), np.int64)
        self.v_m = np.zeros((c.n_layers, c.seq_len, nh), np.int64)
        self.v_e = np.zeros((c.n_layers, c.seq_len, nh), np.int64)
        self.record = None                    # dict: name -> vector, when recording

    def _rec(self, name, v):
        if self.record is not None:
            self.record[f"{self.pos}/{name}"] = np.asarray(v).copy()

    def _mv(self, mat: QMatrix, x8, scale):
        return F.matvec(mat.f, x8, mat.m, mat.e, scale)

    def _quant(self, x, name):
        q, s = F.quantize(x, x.size)
        self._rec(name + ".q", q)
        return q, s[0]

    def forward(self, token: int, pos: int) -> np.ndarray:
        qm, c = self.qm, self.cfg
        hs = c.head_size
        self.pos = pos
        emb = qm.embedding
        x = F.dequant(emb.w[token], (int(emb.m[token]), int(emb.e[token])))
        self._rec("x", x)
        cos, sin = qm.rope_cos[pos], qm.rope_sin[pos]

        for l, L in enumerate(qm.layers):
            xb = F.rmsnorm(x, L.rms_att)
            self._rec(f"l{l}.att_norm", xb)
            xq, xs = self._quant(xb, f"l{l}.att_norm")
            q = F.rope(self._mv(L.wq, xq, xs), cos, sin, hs)
            k = F.rope(self._mv(L.wk, xq, xs), cos, sin, hs)
            v = self._mv(L.wv, xq, xs)
            self._rec(f"l{l}.q", q)
            self._rec(f"l{l}.k", k)
            self._rec(f"l{l}.v", v)

            kq, ks = F.quantize(k, hs)
            vq, vs = F.quantize(v, hs)
            self.k[l, pos], self.v[l, pos] = kq, vq
            self.k_m[l, pos], self.k_e[l, pos] = [s[0] for s in ks], [s[1] for s in ks]
            self.v_m[l, pos], self.v_e[l, pos] = [s[0] for s in vs], [s[1] for s in vs]

            att = np.empty(c.dim, np.int64)
            for h in range(c.n_heads):
                sl = slice(h * hs, (h + 1) * hs)
                g = c.kv_head(h)
                kv = slice(g * hs, (g + 1) * hs)
                qq, qs = F.quantize(q[sl], hs)
                s = F.matvec(self.k[l, :pos + 1, kv], qq, self.k_m[l, :pos + 1, g], self.k_e[l, :pos + 1, g], qs[0])
                p = F.softmax(s)
                pv = F.mul_scales(p, self.v_m[l, :pos + 1, g], self.v_e[l, :pos + 1, g], P_FRAC)
                pq, ps = F.quantize(pv, pos + 1)
                vt = np.ascontiguousarray(self.v[l, :pos + 1, kv].T)
                att[sl] = F.matvec(vt, pq, np.full(hs, P_ROW[0]), np.full(hs, P_ROW[1]), ps[0])
                self._rec(f"l{l}.h{h}.scores", s)
                self._rec(f"l{l}.h{h}.probs", p)
            self._rec(f"l{l}.att", att)

            aq, as_ = self._quant(att, f"l{l}.att")
            x = F.add(x, self._mv(L.wo, aq, as_))
            self._rec(f"l{l}.x_att", x)

            xb = F.rmsnorm(x, L.rms_ffn)
            xq, xs = self._quant(xb, f"l{l}.ffn_norm")
            gate = F.silu_mul(self._mv(L.w1, xq, xs), self._mv(L.w3, xq, xs))
            self._rec(f"l{l}.ffn_gate", gate)
            for b, w2 in zip(blocks(c.hidden_dim), L.w2):
                gq, gs = self._quant(gate[b], f"l{l}.ffn_gate" + (f"{b.start}" if b.start else ""))
                x = F.add(x, self._mv(w2, gq, gs))
            self._rec(f"l{l}.x_ffn", x)

        xb = F.rmsnorm(x, qm.rms_final)
        xq, xs = self._quant(xb, "final_norm")
        logits = self._mv(emb, xq, xs)
        self._rec("logits", logits)
        return logits
