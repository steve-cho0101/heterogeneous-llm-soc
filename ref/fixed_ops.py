"""Integer operations of the fixed-point model: one function per NPU or VPU
command. The hardware must give exactly these results; its unit tests call
these functions. Integers only: floats appear only in the offline tables
(make_tables), never in the ops.

Formats
  activations   int32, Q16.16 (16 fractional bits), saturated to int32
  matvec input  int8 in [-127, 127], with a scale
  scale         a pair (M, e): the real value M * 2**-e, with M in [2**30, 2**31)
                (or M = 0 for zero). Products of scales stay pairs (pair_mul).
  rounding      rs(v, s) = (v + 2**(s-1)) >> s: round half up, s >= 1

Every intermediate fits in int64; the bounds are asserted.
"""

import math

import numpy as np

I32_MIN, I32_MAX = -(1 << 31), (1 << 31) - 1
Q = 16                          # fractional bits of activations
ONE = 1 << Q


# ---------------------------------------------------------------------------
# Rounding, saturation, scale pairs
# ---------------------------------------------------------------------------
def rs(v, s):
    """Round-half-up right shift by s >= 1 (element-wise when arrays)."""
    v = np.asarray(v, np.int64)
    s = np.asarray(s, np.int64)
    assert np.all((s >= 1) & (s <= 62)), f"shift out of range: {s}"
    return (v + (np.int64(1) << (s - 1))) >> s


def sat32(v):
    return np.clip(np.asarray(v, np.int64), I32_MIN, I32_MAX)


ZERO_PAIR = (0, 31)


def pair_from_float(f: float) -> tuple[int, int]:
    """Offline only: the pair nearest a non-negative real."""
    if f == 0:
        return ZERO_PAIR
    e = 30 - math.floor(math.log2(f))
    m = math.floor(f * 2.0 ** e + 0.5)
    if m == 1 << 31:
        m, e = 1 << 30, e - 1
    assert (1 << 30) <= m < (1 << 31)
    return m, e


def pair_from_int(n: int) -> tuple[int, int]:
    """An integer 1 <= n < 2**31 as a pair (exact): normalize by its bit length."""
    assert 1 <= n < (1 << 31)
    b = n.bit_length()
    return n << (31 - b), 31 - b


def pair_mul(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
    """Product of two pairs, renormalized."""
    (ma, ea), (mb, eb) = a, b
    if ma == 0 or mb == 0:
        return ZERO_PAIR
    p = ma * mb                                 # in [2**60, 2**62)
    if p >= 1 << 61:
        m, e = int(rs(p, 31)), ea + eb - 31
    else:
        m, e = int(rs(p, 30)), ea + eb - 30
    if m == 1 << 31:
        m, e = 1 << 30, e - 1
    return m, e


def pair_value(p) -> float:
    return p[0] * 2.0 ** -p[1]


# ---------------------------------------------------------------------------
# Tables (built offline, stored in memory / LUT ROMs)
# ---------------------------------------------------------------------------
LOG2E = math.floor(math.log2(math.e) * 2 ** 30 + 0.5)          # Q2.30
EXP2_BITS = 8                                                   # 256 intervals over [0, 1)
EXP2_LUT = np.array([math.floor(2.0 ** (k / 2 ** EXP2_BITS) * 2 ** 30 + 0.5)
                     for k in range(2 ** EXP2_BITS + 1)], np.int64)   # Q2.30, 2**f
SIG_RANGE = 16                                                  # sigmoid table covers [-16, 16)
SIG_STEP_BITS = 5                                               # step 1/32: 1024 intervals
SIG_LUT = np.array([math.floor(1.0 / (1.0 + math.exp(SIG_RANGE - k / 2 ** SIG_STEP_BITS)) * 2 ** 30 + 0.5)
                    for k in range(2 * SIG_RANGE * 2 ** SIG_STEP_BITS + 1)], np.int64)   # Q2.30
INV127 = pair_from_float(1.0 / (127 * ONE))   # quantize: scale = max / 127, max in Q16.16
RMS_EPS = math.floor(1e-5 * 2 ** (2 * Q) + 0.5)                 # Q32.32
ROPE_BITS = 30                                                  # cos/sin table: Q2.30


def rope_table(seq_len: int, head_size: int, base: float = 10000.0) -> tuple[np.ndarray, np.ndarray]:
    """cos and sin of pos * base**(-2j/head_size), shape (seq_len, head_size/2), Q2.30."""
    j = np.arange(head_size // 2)
    theta = base ** (-(2 * j) / head_size)
    ang = np.arange(seq_len)[:, None] * theta[None, :]
    to = lambda a: np.floor(a * 2 ** ROPE_BITS + 0.5).astype(np.int64)
    return to(np.cos(ang)), to(np.sin(ang))


# ---------------------------------------------------------------------------
# NPU
# ---------------------------------------------------------------------------
def matvec(w: np.ndarray, x: np.ndarray, row_m: np.ndarray, row_e: np.ndarray, vec: tuple[int, int]) -> np.ndarray:
    """y = W x, rescaled to Q16.16.

    w: int8 (rows, cols); x: int8 (cols,); row scales as pairs (row_m, row_e),
    one per row; vec: the pair of x's scale. Real result: acc * row * vec.
      acc = sum(w * x)                      int32, exact
      t   = sat32(rs(acc * row_m, row_e - 16))   acc * row, Q16.16
      y   = sat32(rs(t * vec_m, vec_e))          * vec

    w may hold the same integers as float32, for speed (BLAS): with cols <= 1024
    every partial sum is an integer below 2**24, so it is exact.
    """
    if w.dtype == np.float32:
        assert w.shape[1] <= 1024
        acc = w @ x.astype(np.float32)
    else:
        acc = w.astype(np.int32) @ x.astype(np.int32)      # |acc| <= 127*127*cols < 2**31
    acc = acc.astype(np.int64)
    assert np.all(row_e - Q >= 1) and vec[1] >= 1
    t = sat32(rs(acc * row_m, row_e - Q))
    return sat32(rs(t * vec[0], vec[1]))


# ---------------------------------------------------------------------------
# VPU
# ---------------------------------------------------------------------------
def quantize(x: np.ndarray, group: int) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """int32 Q16.16 -> int8, one scale per `group` elements: q = round(x * 127 / max|x|).

      m = max(max|x| over the group, 1), saturated to 2**31 - 1
      b = bit length of m;  r = (127 << (b + 23)) // m      in (127 * 2**23, 127 * 2**24]
      q = clip(rs(x * r, b + 23), -127, 127)
      scale = pair_mul(pair_from_int(m), INV127)            max / 127, as a real
    """
    x = np.asarray(x, np.int64)
    assert x.size % group == 0
    q = np.empty(x.size, np.int8)
    scales = []
    for g in range(x.size // group):
        xs = x[g * group:(g + 1) * group]
        m = int(min(max(int(np.abs(xs).max()), 1), I32_MAX))
        b = m.bit_length()
        r = (127 << (b + 23)) // m
        q[g * group:(g + 1) * group] = np.clip(rs(xs * r, b + 23), -127, 127)
        scales.append(pair_mul(pair_from_int(m), INV127))
    return q, scales


def dequant(q: np.ndarray, scale: tuple[int, int]) -> np.ndarray:
    """int8 with a scale -> int32 Q16.16 (token embedding row)."""
    assert scale[1] - Q >= 1
    return sat32(rs(q.astype(np.int64) * scale[0], scale[1] - Q))


def rmsnorm(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """x / sqrt(mean(x**2) + 1e-5) * w; x, w int32 Q16.16.

      ss  = sum(x**2), 64-bit saturating            Q32.32
      v   = ss // n + RMS_EPS                        mean square, Q32.32 (>= 2**15)
      k   = (62 - bit length of v) // 2              normalize: v << 2k has 61 or 62 bits
      r   = isqrt(v << 2k)                           rms * 2**(16 + k), in [2**30, 2**31)
      inv = (1 << 60) // r                           in (2**29, 2**30]
      z   = rs(x * inv, 44 - k)                      x / rms, Q16.16
      out = sat32(rs(z * w, 16))
    """
    xs = [int(v) for v in x]
    ss = min(sum(v * v for v in xs), (1 << 63) - 1)
    v = ss // len(xs) + RMS_EPS
    k = max(0, (62 - v.bit_length()) // 2)
    r = math.isqrt(v << (2 * k))
    inv = (1 << 60) // r
    z = sat32(rs(np.asarray(x, np.int64) * inv, 44 - k))
    return sat32(rs(z * w.astype(np.int64), Q))


def rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray, head_size: int) -> np.ndarray:
    """Rotate adjacent pairs (x[2j], x[2j+1]) of each head by the table row (Q2.30)."""
    x = np.asarray(x, np.int64).reshape(-1, head_size)
    x0, x1 = x[:, 0::2], x[:, 1::2]
    out = np.empty_like(x)
    out[:, 0::2] = sat32(rs(x0 * cos - x1 * sin, ROPE_BITS))
    out[:, 1::2] = sat32(rs(x0 * sin + x1 * cos, ROPE_BITS))
    return out.reshape(-1)


def exp_neg(d: np.ndarray) -> np.ndarray:
    """exp(d) for d <= 0, Q16.16 in and out: 2**(d * log2 e), the fraction by table.

      y = rs(d * LOG2E, 30);  n = y >> 16 (<= 0);  f = y & 0xFFFF
      2**f by linear interpolation in EXP2_LUT (Q2.30), then >> (14 - n)
    """
    d = np.asarray(d, np.int64)
    assert np.all(d <= 0) and np.all(d >= I32_MIN)
    y = rs(d * LOG2E, 30)
    n = y >> Q
    f = y & (ONE - 1)
    sh = Q - EXP2_BITS
    i, fr = f >> sh, f & ((1 << sh) - 1)
    v = EXP2_LUT[i] + rs((EXP2_LUT[i + 1] - EXP2_LUT[i]) * fr, sh)
    s = 14 - n
    out = rs(v, np.minimum(s, 62))
    return np.where(s > 62, 0, out)


def softmax(x: np.ndarray) -> np.ndarray:
    """Q16.16 in, probabilities Q16.16 out.

      e = exp_neg(max(x - max(x), I32_MIN));  S = sum(e) (>= 2**16)
      r = (1 << 46) // S  (<= 2**30);  p = rs(e * r, 30)
    """
    x = np.asarray(x, np.int64)
    e = exp_neg(np.maximum(x - x.max(), I32_MIN))
    s = int(e.sum())
    r = (1 << 46) // s
    return rs(e * r, 30)


def sigmoid_q30(a: np.ndarray) -> np.ndarray:
    """sigmoid(a) in Q2.30 for a in Q16.16: linear interpolation in SIG_LUT over [-16, 16)."""
    u = np.clip(np.asarray(a, np.int64) + SIG_RANGE * ONE, 0, 2 * SIG_RANGE * ONE - 1)
    sh = Q - SIG_STEP_BITS
    i, fr = u >> sh, u & ((1 << sh) - 1)
    return SIG_LUT[i] + rs((SIG_LUT[i + 1] - SIG_LUT[i]) * fr, sh)


def silu_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """silu(a) * b, Q16.16: silu = rs(a * sigmoid_q30(a), 30)."""
    a = np.asarray(a, np.int64)
    s = sat32(rs(a * sigmoid_q30(a), 30))
    return sat32(rs(s * np.asarray(b, np.int64), Q))


def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return sat32(np.asarray(a, np.int64) + np.asarray(b, np.int64))


def mul_scales(x: np.ndarray, m: np.ndarray, e: np.ndarray, out_frac: int = Q) -> np.ndarray:
    """x * scale[i] per element (pairs m, e), with the result given out_frac
    fractional bits instead of x's 16 (attention: probabilities times V scales)."""
    s = np.asarray(e, np.int64) - (out_frac - Q)
    return sat32(rs(np.asarray(x, np.int64) * m, s))


def argmax(x: np.ndarray) -> int:
    """Index of the largest value; the first one on ties."""
    return int(np.argmax(x))
