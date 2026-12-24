"""Float weights -> the fixed-point model's data (offline; floats allowed here).

  matrices    int8, one scale per output row: max|row| / 127, as a pair
  Wq          scaled by 1/sqrt(head_size) first, so scores need no extra step
  RMS weights Q16.16
  RoPE        cos/sin table, Q2.30
  W2          in column blocks of at most 1024 (the units' vector limit); each
              block's input has its own scale, and the products are added
"""

import dataclasses
import functools
import math

import numpy as np

from . import fixed_ops as F
from .model import Config, Weights


@dataclasses.dataclass
class QMatrix:
    w: np.ndarray          # int8 (rows, cols)
    m: np.ndarray          # int64 (rows,): scale pairs
    e: np.ndarray

    @functools.cached_property
    def f(self):           # w as float32: F.matvec is exact on it, and fast
        return self.w.astype(np.float32)


@dataclasses.dataclass
class QLayer:
    rms_att: np.ndarray    # int32 Q16.16
    wq: QMatrix
    wk: QMatrix
    wv: QMatrix
    wo: QMatrix
    rms_ffn: np.ndarray
    w1: QMatrix
    w2: list[QMatrix]      # column blocks (blocks())
    w3: QMatrix


@dataclasses.dataclass
class QModel:
    cfg: Config
    embedding: QMatrix     # token rows; also the classifier
    layers: list[QLayer]
    rms_final: np.ndarray
    rope_cos: np.ndarray   # (seq_len, head_size/2) Q2.30
    rope_sin: np.ndarray


def qmatrix(w: np.ndarray) -> QMatrix:
    w = np.asarray(w, np.float64)
    amax = np.abs(w).max(axis=1)
    scale = amax / 127.0
    safe = np.where(scale > 0, scale, 1.0)
    q = np.clip(np.floor(w / safe[:, None] + 0.5), -127, 127).astype(np.int8)
    pairs = [F.pair_from_float(float(s)) for s in scale]
    return QMatrix(q, np.array([p[0] for p in pairs], np.int64), np.array([p[1] for p in pairs], np.int64))


def q16(v: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(v, np.float64) * F.ONE + 0.5).astype(np.int64)


MAX_N = 1024               # elements per vector: the NPU's input and the VPU's buffers


def blocks(n: int) -> list[slice]:
    """A vector of n elements in equal parts the units can hold."""
    parts = -(-n // MAX_N)
    while parts > 1 and (n % parts or n // parts % 64):      # whole beats per row
        parts += 1
    return [slice(i, i + n // parts) for i in range(0, n, n // parts)]


def quantize(w: Weights) -> QModel:
    c = w.cfg
    att_scale = 1.0 / math.sqrt(c.head_size)
    layers = [QLayer(rms_att=q16(w.rms_att[l]), wq=qmatrix(w.wq[l] * att_scale), wk=qmatrix(w.wk[l]),
                     wv=qmatrix(w.wv[l]), wo=qmatrix(w.wo[l]), rms_ffn=q16(w.rms_ffn[l]),
                     w1=qmatrix(w.w1[l]), w2=[qmatrix(w.w2[l][:, b]) for b in blocks(c.hidden_dim)], w3=qmatrix(w.w3[l]))
              for l in range(c.n_layers)]
    cos, sin = F.rope_table(c.seq_len, c.head_size, c.rope_theta)
    return QModel(cfg=c, embedding=qmatrix(w.token_embedding), layers=layers, rms_final=q16(w.rms_final),
                  rope_cos=cos, rope_sin=sin)
