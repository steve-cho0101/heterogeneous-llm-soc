"""Tests of the reference: each integer op against float math, and golden
token sequences of the fixed-point model (the hardware must reproduce them).

    python3 -m pytest tests          # or: make ref-test
"""

import math

import numpy as np
import pytest

from ref import fixed_ops as F
from ref import model as M

rng = np.random.default_rng(1)


def q16(v):
    return np.floor(np.asarray(v, np.float64) * 65536 + 0.5).astype(np.int64)


def test_pairs():
    for f in [1e-9, 3.7e-5, 0.5, 1.0, 1.5, 12345.678]:
        p = F.pair_from_float(f)
        assert abs(F.pair_value(p) / f - 1) < 2 ** -30
    for n in [1, 2, 3, 127, 65536, 2 ** 31 - 1]:
        assert F.pair_value(F.pair_from_int(n)) == n
    for _ in range(1000):
        a, b = 10 ** rng.uniform(-8, 4), 10 ** rng.uniform(-8, 4)
        p = F.pair_mul(F.pair_from_float(a), F.pair_from_float(b))
        assert (1 << 30) <= p[0] < (1 << 31)
        assert abs(F.pair_value(p) / (a * b) - 1) < 2 ** -28


def test_rs_rounds_half_up():
    assert list(F.rs(np.array([5, 6, 7, -5, -6, -7]), 2)) == [1, 2, 2, -1, -1, -2]


def test_quantize():
    for n, group, amp in [(288, 288, 3.0), (288, 48, 0.01), (64, 16, 200.0), (7, 7, 1e-4)]:
        x = q16(rng.standard_normal(n) * amp)
        q, scales = F.quantize(x, group)
        for g, s in enumerate(scales):
            xs = x[g * group:(g + 1) * group]
            m = max(int(np.abs(xs).max()), 1)
            want = np.clip(np.round(xs * 127 / m), -127, 127)
            assert np.all(np.abs(q[g * group:(g + 1) * group] - want) <= 1)
            assert np.abs(q[g * group:(g + 1) * group]).max() == (127 if m > 1 else 0) or m == 1
            assert abs(F.pair_value(s) * 65536 * 127 / m - 1) < 2 ** -28


def test_quantize_zero_and_extremes():
    q, s = F.quantize(np.zeros(16, np.int64), 16)
    assert not q.any()
    q, s = F.quantize(np.array([F.I32_MIN, F.I32_MAX, 0, 1]), 4)
    assert list(q[:3]) == [-127, 127, 0]


def test_matvec():
    for rows, cols in [(288, 288), (768, 288), (48, 256), (1, 1)]:
        w = rng.standard_normal((rows, cols)) * 0.05
        x = rng.standard_normal(cols)
        ws = np.abs(w).max(axis=1) / 127
        wq = np.round(w / ws[:, None]).astype(np.int8)
        pairs = [F.pair_from_float(s) for s in ws]
        xq, xs = F.quantize(q16(x), cols)
        y = F.matvec(wq, xq, np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs]), xs[0])
        exact = (wq.astype(np.float64) * ws[:, None]) @ (xq * F.pair_value(xs[0]))
        assert np.all(np.abs(y / 65536 - exact) <= 2 / 65536 + 1e-6 * np.abs(exact))


def test_dequant():
    q = rng.integers(-127, 128, 288).astype(np.int8)
    s = F.pair_from_float(0.0123)
    assert np.all(np.abs(F.dequant(q, s) / 65536 - q * 0.0123) <= 1 / 65536)


def test_exp_neg():
    d = np.concatenate([np.array([0, -1, -65536, F.I32_MIN]), -rng.integers(0, 20 * 65536, 5000)])
    got = F.exp_neg(d) / 65536
    want = np.exp(d / 65536)
    assert np.max(np.abs(got - want)) <= 1.5 / 65536
    assert F.exp_neg(np.array([0]))[0] == 65536


def test_softmax():
    for n, amp in [(1, 1), (5, 1), (256, 3), (256, 30)]:
        x = rng.standard_normal(n) * amp
        p = F.softmax(q16(x)) / 65536
        e = np.exp(x - x.max())
        assert np.max(np.abs(p - e / e.sum())) <= 3 / 65536
        assert abs(p.sum() - 1) <= n / 65536


def test_silu_mul():
    a = rng.uniform(-20, 20, 5000)
    b = rng.uniform(-4, 4, 5000)
    af, bf = q16(a) / 65536, q16(b) / 65536          # the inputs as the op sees them
    sig = F.sigmoid_q30(q16(a)) / 2 ** 30
    assert np.max(np.abs(sig - 1 / (1 + np.exp(-af)))) < 1.5e-5
    got = F.silu_mul(q16(a), q16(b)) / 65536
    want = af / (1 + np.exp(-af)) * bf
    assert np.max(np.abs(got - want) / (1 + np.abs(bf))) <= 2 / 65536


def test_rmsnorm():
    for amp in [0.001, 1.0, 50.0]:
        x = rng.standard_normal(288) * amp
        w = 1 + 0.1 * rng.standard_normal(288)
        got = F.rmsnorm(q16(x), q16(w)) / 65536
        xf, wf = q16(x) / 65536, q16(w) / 65536
        want = wf * xf / np.sqrt(np.mean(xf ** 2) + 1e-5)
        assert np.max(np.abs(got - want)) <= 4 / 65536 + 1e-6 * np.max(np.abs(want))


def test_rope():
    hs = 48
    cos, sin = F.rope_table(256, hs)
    x = rng.standard_normal(288) * 3
    for pos in [0, 1, 100, 255]:
        got = F.rope(q16(x), cos[pos], sin[pos], hs) / 65536
        th = 10000.0 ** (-(2 * np.arange(hs // 2)) / hs)
        c, s = np.tile(np.cos(pos * th), 6), np.tile(np.sin(pos * th), 6)
        xf = q16(x) / 65536
        want = np.empty(288)
        want[0::2] = xf[0::2] * c - xf[1::2] * s
        want[1::2] = xf[0::2] * s + xf[1::2] * c
        assert np.max(np.abs(got - want)) <= 2 / 65536


def test_saturation():
    big = np.array([F.I32_MAX, F.I32_MIN])
    assert list(F.add(big, big)) == [F.I32_MAX, F.I32_MIN]


def test_matvec_float32_is_exact():
    """The fast path at its largest sums: 1024 products of 127 x 127."""
    x = np.full(1024, 127, np.int8)
    w = rng.integers(-127, 128, (64, 1024)).astype(np.int8)
    w[0], w[1] = 127, -127
    pairs = [F.pair_from_float(10 ** rng.uniform(-6, 0)) for _ in range(64)]
    m, e = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    for v in (x, rng.integers(-127, 128, 1024).astype(np.int8)):
        vec = F.pair_from_float(3e-4)
        assert np.array_equal(F.matvec(w, v, m, e, vec), F.matvec(w.astype(np.float32), v, m, e, vec))


def test_blocks():
    from ref.quantize import blocks
    assert blocks(768) == [slice(0, 768)] and blocks(1024) == [slice(0, 1024)]
    assert blocks(1536) == [slice(0, 768), slice(768, 1536)]


# ---------------------------------------------------------------------------
# Golden tokens: the fixed-point model's output, pinned. A change here means
# the arithmetic changed, and the hardware must change with it.
# ---------------------------------------------------------------------------
def fixed_run(name, prompt, steps):
    """Tokens, and a hash of every position's logits."""
    import hashlib
    from ref.fixed_model import FixedModel
    from ref.quantize import quantize
    from ref.run import generate
    net = FixedModel(quantize(M.get(name)))
    h = hashlib.sha256()
    fwd = net.forward

    def forward(token, pos):
        logits = fwd(token, pos)
        h.update(logits.astype("<i4").tobytes())
        return logits

    net.forward = forward
    toks = generate(net, prompt, steps)
    return toks, h.hexdigest()[:16]


# A random prompt, so the small model sees varied tokens (alone it repeats one)
SMALL_PROMPT = [1] + [int(t) for t in np.random.default_rng(7).integers(3, 512, 31)]
SMALL_GOLDEN = ([
    1, 483, 321, 351, 459, 297, 397, 427, 117, 31, 155, 148, 447, 467, 5, 257, 421, 69, 408,
    63, 241, 418, 157, 176, 144, 369, 132, 507, 229, 246, 259, 299, 289, 289, 289, 289, 289,
    289, 289, 289, 289, 289, 289, 289, 289, 289, 289, 289, 289, 289, 289, 289, 289, 289,
    289, 289, 289, 289, 289, 289, 289, 289, 289, 289, 289],
    "5ce824ee1878ed35")
# 'Once upon a time, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big, red ball in the sky. It was the sun! She thought it was'
STORIES_GOLDEN = ([
    1, 9038, 2501, 263, 931, 29892, 727, 471, 263, 2217, 7826, 4257, 365, 2354, 29889, 2296,
    18012, 304, 1708, 5377, 297, 278, 6575, 845, 457, 29889, 3118, 2462, 29892, 1183, 4446,
    263, 4802, 29892, 2654, 8287, 297, 278, 14744, 29889, 739, 471, 278, 6575, 29991, 2296,
    2714, 372, 471],
    "b857a85ff5c6e484")
# The chat model's structure (shared K/V heads, split FFN vectors), random weights
SMALL_CHAT_GOLDEN = ([
    1, 483, 321, 351, 459, 297, 397, 427, 117, 31, 155, 148, 447, 467, 5, 257, 421, 69, 408,
    63, 241, 418, 157, 176, 144, 369, 132, 507, 229, 246, 259, 299, 298, 207, 226, 390, 438,
    438, 229, 283, 472, 396, 17, 140, 306, 306, 306, 306, 306, 306, 382, 462, 438, 438, 438,
    438, 438, 438, 438, 438, 438, 438, 438, 438, 438],
    "67bf2729d079bf70")
# ... and the 360M chat model's (15 heads share 5 K/V heads, FFN vectors in 4 blocks)
SMALL_CHAT4_GOLDEN = ([
    1, 483, 321, 351, 459, 297, 397, 427, 117, 31, 155, 148, 447, 467, 5, 257, 421, 69, 408,
    63, 241, 418, 157, 176, 144, 369, 132, 507, 229, 246, 259, 299, 221, 474, 296, 212, 137,
    70, 70, 70, 70, 474, 490, 490, 490, 490, 23, 59, 347, 113, 60, 430, 327, 195, 59, 220,
    498, 378, 99, 460, 460, 460, 476, 59, 465],
    "7cd8386725acc71f")
TOKENS = [1589, 506, 216, 34, 27, 34, 446, 216, 33, 34, 35, 36, 28, 37366, 8866, 1792, 216, 33]
TOKENS += [34, 216, 10907]
# "What is the capital of France?" -> "The capital of France is Paris."
CHAT_PROMPT = [
    1, 9690, 198, 2683, 359, 253, 5356, 5646, 11173, 3365, 3511, 308, 34519, 28, 7018, 411,
    407, 19712, 8182, 2, 198, 1, 4093, 198, 1780, 314, 260, 3575, 282, 4649, 47, 2, 198, 1,
    520, 9531, 198]
CHAT_GOLDEN = ([
    504, 3575, 282, 4649, 314, 7042, 30],
    "2920179e0aac5ff0")
CHAT_360M_GOLDEN = (CHAT_GOLDEN[0], "6cc7e5f766fff98c")      # the same answer


def test_golden_small():
    got = fixed_run("small", SMALL_PROMPT, 64)
    assert got == SMALL_GOLDEN, got


@pytest.mark.skipif(not (M.MODELS / "stories15M.bin").exists(), reason="run `make models`")
def test_golden_stories15M():
    from ref.tokenizer import Tokenizer
    tok = Tokenizer(M.MODELS / "tokenizer.bin")
    got = fixed_run("stories15M", tok.encode("Once upon a time"), 48)
    assert got == STORIES_GOLDEN, got


def test_golden_small_chat():
    got = fixed_run("small_chat", SMALL_PROMPT, 64)
    assert got == SMALL_CHAT_GOLDEN, got


def test_golden_small_chat4():
    got = fixed_run("small_chat4", SMALL_PROMPT, 64)
    assert got == SMALL_CHAT4_GOLDEN, got


def test_blocks():
    """W2's blocks: equal, at most 1024, whole 64-byte beats, as few as possible."""
    from ref.quantize import blocks
    assert [[b.stop - b.start for b in blocks(n)] for n in (176, 1024, 1536, 2560)] == [[176], [1024], [768] * 2, [640] * 4]


needs_chat = pytest.mark.skipif(not (M.MODELS / "smollm2/model.safetensors").exists(), reason="run `make chat-model`")


@needs_chat
def test_golden_chat():
    toks, h = fixed_run("smollm2", CHAT_PROMPT, 60)
    assert (toks[len(CHAT_PROMPT):], h) == CHAT_GOLDEN, (toks, h)


@pytest.mark.skipif(not (M.MODELS / "smollm2-360m/model.safetensors").exists(), reason="run `make chat-model CHAT=smollm2-360m`")
def test_golden_chat_360m():
    toks, h = fixed_run("smollm2-360m", CHAT_PROMPT, 60)
    assert (toks[len(CHAT_PROMPT):], h) == CHAT_360M_GOLDEN, (toks, h)


@needs_chat
def test_chat_tokenizer():
    """Pinned from the official tokenizer (tokenizers.Tokenizer on the same file)."""
    from ref.chat import turn
    from ref.tokenizer import BpeTokenizer
    tok = BpeTokenizer(M.MODELS / "smollm2/tokenizer.json")
    assert turn(tok, "What is the capital of France?") == CHAT_PROMPT
    text = "It's 2+2 = 1234, café\n\n  x 12  ok"
    ids = tok.encode(text)
    assert ids == TOKENS
    assert b"".join(tok.decode(0, t) for t in ids).decode() == text
    assert not set(tok.encode("<|im_end|>\x06")) & set(tok.special.values())    # typed text is never special


@needs_chat
def test_chat_turns():
    """A second turn continues the cache: the same as running the whole conversation."""
    from ref.chat import Chat, turn
    from ref.fixed_model import FixedModel
    from ref.quantize import quantize
    from ref.run import generate
    from ref.tokenizer import BpeTokenizer
    tok = BpeTokenizer(M.MODELS / "smollm2/tokenizer.json")
    qm = quantize(M.get("smollm2"))
    chat = Chat(FixedModel(qm), tok)
    a, b = chat.ask("Hi!", limit=8), chat.ask("What is 1 + 1?", limit=8)
    whole = turn(tok, "Hi!") + a + turn(tok, "What is 1 + 1?", first=False)
    assert generate(FixedModel(qm), whole, len(whole) + 7)[len(whole):] == b
