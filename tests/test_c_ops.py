"""The C ops (sw/llm/ops.c, run on the core) against ref/fixed_ops.py: bit
for bit, on random inputs including extremes. Built natively as a shared
library and called through ctypes.
"""

import ctypes
import pathlib
import subprocess

import numpy as np
import pytest

from ref import fixed_ops as F

ROOT = pathlib.Path(__file__).resolve().parent.parent
LIB = ROOT / "build" / "llm" / "libops.so"
rng = np.random.default_rng(3)


@pytest.fixture(scope="module")
def ops():
    LIB.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", str(LIB), str(ROOT / "sw/llm/ops.c")], check=True)
    lib = ctypes.CDLL(str(LIB))

    class Consts(ctypes.Structure):
        _fields_ = [("log2e", ctypes.c_int32), ("inv127_m", ctypes.c_int32), ("inv127_e", ctypes.c_int32),
                    ("rms_eps", ctypes.c_int32), ("exp2_bits", ctypes.c_int), ("sig_range", ctypes.c_int),
                    ("sig_step_bits", ctypes.c_int), ("exp2_lut", ctypes.c_void_p), ("sig_lut", ctypes.c_void_p)]

    lib.exp2 = np.ascontiguousarray(F.EXP2_LUT, np.uint32)       # kept alive with the library
    lib.sig = np.ascontiguousarray(F.SIG_LUT, np.uint32)
    c = Consts(F.LOG2E, F.INV127[0], F.INV127[1], F.RMS_EPS, F.EXP2_BITS, F.SIG_RANGE, F.SIG_STEP_BITS,
               lib.exp2.ctypes.data, lib.sig.ctypes.data)
    lib.ops_init(ctypes.byref(c))
    return lib


def p(a):
    return a.ctypes.data_as(ctypes.c_void_p)


def i32(a):
    return np.ascontiguousarray(a, np.int32)


def q16(v):
    return np.clip(np.floor(np.asarray(v) * 65536 + 0.5), F.I32_MIN, F.I32_MAX).astype(np.int64)


def vectors(n, count=40):
    """Random Q16.16 vectors over many magnitudes, plus extremes."""
    for k in range(count):
        yield q16(rng.standard_normal(n) * 10 ** rng.uniform(-4, 3.5))
    yield np.zeros(n, np.int64)
    yield np.full(n, F.I32_MAX, np.int64)
    yield np.where(np.arange(n) % 2, F.I32_MIN, F.I32_MAX).astype(np.int64)


@pytest.mark.parametrize("n,group", [(288, 288), (288, 48), (64, 16), (5, 5), (256, 256)])
def test_quantize(ops, n, group):
    for x in vectors(n):
        q = np.zeros(n, np.int8)
        sm, se = np.zeros(n // group, np.int32), np.zeros(n // group, np.int32)
        ops.op_quantize(p(i32(x)), n, group, p(q), 1, p(sm), p(se))
        wq, ws = F.quantize(x, group)
        assert np.array_equal(q, wq)
        assert [tuple(t) for t in zip(sm, se)] == ws


def test_quantize_strided(ops):
    x = q16(rng.standard_normal(64))
    q = np.zeros(64 * 7, np.int8)
    sm, se = np.zeros(4, np.int32), np.zeros(4, np.int32)
    ops.op_quantize(p(i32(x)), 64, 16, p(q), 7, p(sm), p(se))
    assert np.array_equal(q[::7], F.quantize(x, 16)[0])


@pytest.mark.parametrize("rows,cols", [(288, 288), (64, 176), (7, 48), (48, 13), (1, 1)])
def test_matvec(ops, rows, cols):
    for _ in range(20):
        w = rng.integers(-127, 128, (rows, cols)).astype(np.int8)
        x = rng.integers(-127, 128, cols).astype(np.int8)
        pairs = [F.pair_from_float(10 ** rng.uniform(-6, 0)) for _ in range(rows)]
        rm, re = i32([a for a, _ in pairs]), i32([b for _, b in pairs])
        vec = F.pair_from_float(10 ** rng.uniform(-7, -2))
        y = np.zeros(rows, np.int32)
        ops.op_matvec(p(w), cols, rows, cols, p(x), p(rm), p(re), 1, vec[0], vec[1], p(y))
        assert np.array_equal(y, F.matvec(w, x, rm.astype(np.int64), re.astype(np.int64), vec))


def test_matvec_strided_and_shared_scale(ops):
    big = rng.integers(-127, 128, (10, 40)).astype(np.int8)          # rows of 40, use 13 columns
    x = rng.integers(-127, 128, 13).astype(np.int8)
    pair = F.pair_from_float(2.0 ** -8)
    m, e = i32([pair[0]]), i32([pair[1]])
    vec = F.pair_from_float(3e-4)
    y = np.zeros(10, np.int32)
    ops.op_matvec(p(big[:, 3:]), 40, 10, 13, p(x), p(m), p(e), 0, vec[0], vec[1], p(y))
    want = F.matvec(big[:, 3:16], x, np.full(10, pair[0]), np.full(10, pair[1]), vec)
    assert np.array_equal(y, want)


def test_dequant(ops):
    for _ in range(50):
        q = rng.integers(-127, 128, 288).astype(np.int8)
        s = F.pair_from_float(10 ** rng.uniform(-6, 0))
        y = np.zeros(288, np.int32)
        ops.op_dequant(p(q), 288, s[0], s[1], p(y))
        assert np.array_equal(y, F.dequant(q, s))


def test_rmsnorm(ops):
    for x in vectors(288):
        w = q16(1 + 0.3 * rng.standard_normal(288))
        y = np.zeros(288, np.int32)
        ops.op_rmsnorm(p(i32(x)), p(i32(w)), 288, p(y))
        assert np.array_equal(y, F.rmsnorm(x, w))


def test_rope(ops):
    cos, sin = F.rope_table(256, 48)
    for x in vectors(288, 10):
        for pos in [0, 1, 77, 255]:
            y = i32(x).copy()
            ops.op_rope(p(y), p(i32(cos[pos])), p(i32(sin[pos])), 288, 48)
            assert np.array_equal(y, F.rope(x, cos[pos], sin[pos], 48))


@pytest.mark.parametrize("n", [1, 2, 17, 256])
def test_softmax(ops, n):
    for x in vectors(n):
        y = np.zeros(n, np.int32)
        ops.op_softmax(p(i32(x)), n, p(y))
        assert np.array_equal(y, F.softmax(x))


def test_mul_scales(ops):
    for _ in range(30):
        x = rng.integers(0, 65537, 100)
        pairs = [F.pair_from_float(10 ** rng.uniform(-4, 1)) for _ in range(100)]
        m = i32(np.repeat([a for a, _ in pairs], 3))                  # stride 3
        e = i32(np.repeat([b for _, b in pairs], 3))
        y = np.zeros(100, np.int32)
        ops.op_mul_scales(p(i32(x)), p(m), p(e), 3, 100, 24, p(y))
        want = F.mul_scales(x, np.array([a for a, _ in pairs]), np.array([b for _, b in pairs]), 24)
        assert np.array_equal(y, want)


def test_silu_mul_add(ops):
    for a in vectors(768, 20):
        b = q16(rng.standard_normal(768) * 3)
        y = np.zeros(768, np.int32)
        ops.op_silu_mul(p(i32(a)), p(i32(b)), 768, p(y))
        assert np.array_equal(y, F.silu_mul(a, b))
        ops.op_add(p(i32(a)), p(i32(b)), 768, p(y))
        assert np.array_equal(y, F.add(a, b))


def test_argmax(ops):
    for _ in range(50):
        x = rng.integers(-5, 5, 1000)                                  # many ties
        assert ops.op_argmax(p(i32(x)), 1000) == F.argmax(x)


def test_pair_mul(ops):
    m, e = ctypes.c_int32(), ctypes.c_int32()
    for _ in range(2000):
        a = F.pair_from_float(10 ** rng.uniform(-9, 4))
        b = F.pair_from_float(10 ** rng.uniform(-9, 4))
        ops.pair_mul(a[0], a[1], b[0], b[1], ctypes.byref(m), ctypes.byref(e))
        assert (m.value, e.value) == F.pair_mul(a, b)
