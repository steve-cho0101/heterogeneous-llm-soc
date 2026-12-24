"""The float model: llama2.c's run.c forward pass in numpy float32."""

import numpy as np

from .model import Weights


def rmsnorm(x, w):
    ss = np.float32(np.mean(x * x, dtype=np.float32) + np.float32(1e-5))
    return w * (x / np.sqrt(ss))


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


class FloatModel:
    def __init__(self, w: Weights):
        self.w = w
        self.cfg = c = w.cfg
        self.k_cache = np.zeros((c.n_layers, c.seq_len, c.kv_dim), np.float32)
        self.v_cache = np.zeros((c.n_layers, c.seq_len, c.kv_dim), np.float32)
        hs = c.head_size
        i = np.arange(0, c.dim, 2)
        self.record = None                    # dict: name -> vector (same names as FixedModel)
        self.freq = (1.0 / np.power(np.float32(c.rope_theta), (i % hs) / np.float32(hs))).astype(np.float32)

    def rope(self, v, pos):
        ang = np.float32(pos) * self.freq[:v.size // 2]         # per head, repeated
        c, s = np.cos(ang), np.sin(ang)
        v0, v1 = v[0::2].copy(), v[1::2].copy()
        out = np.empty_like(v)
        out[0::2] = v0 * c - v1 * s
        out[1::2] = v0 * s + v1 * c
        return out

    def _rec(self, name, v):
        if self.record is not None:
            self.record[f"{self.pos}/{name}"] = np.asarray(v).copy()

    def forward(self, token: int, pos: int) -> np.ndarray:
        w, c = self.w, self.w.cfg
        hs = c.head_size
        self.pos = pos
        x = w.token_embedding[token].copy()
        self._rec("x", x)
        for l in range(c.n_layers):
            xb = rmsnorm(x, w.rms_att[l])
            self._rec(f"l{l}.att_norm", xb)
            q = self.rope(w.wq[l] @ xb, pos)
            self.k_cache[l, pos] = self.rope(w.wk[l] @ xb, pos)
            self.v_cache[l, pos] = w.wv[l] @ xb
            self._rec(f"l{l}.q", q / np.sqrt(np.float32(hs)))       # fixed folds 1/sqrt(hs) into Wq
            self._rec(f"l{l}.k", self.k_cache[l, pos])
            self._rec(f"l{l}.v", self.v_cache[l, pos])
            att = np.empty(c.dim, np.float32)
            for h in range(c.n_heads):
                sl = slice(h * hs, (h + 1) * hs)
                g = c.kv_head(h)
                kv = slice(g * hs, (g + 1) * hs)
                scores = (self.k_cache[l, :pos + 1, kv] @ q[sl]) / np.sqrt(np.float32(hs))
                p = softmax(scores)
                att[sl] = p @ self.v_cache[l, :pos + 1, kv]
                self._rec(f"l{l}.h{h}.scores", scores)
                self._rec(f"l{l}.h{h}.probs", p)
            self._rec(f"l{l}.att", att)
            x = x + w.wo[l] @ att
            self._rec(f"l{l}.x_att", x)
            xb = rmsnorm(x, w.rms_ffn[l])
            h1, h3 = w.w1[l] @ xb, w.w3[l] @ xb
            g = h1 / (np.float32(1) + np.exp(-h1)) * h3
            self._rec(f"l{l}.ffn_gate", g)
            x = x + w.w2[l] @ g
            self._rec(f"l{l}.x_ffn", x)
        x = rmsnorm(x, w.rms_final)
        logits = w.token_embedding @ x
        self._rec("logits", logits)
        return logits
