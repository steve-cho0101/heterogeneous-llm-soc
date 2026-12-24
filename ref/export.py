"""The model image: everything the C program needs, as one binary loaded at
the shared range (0x4000_0000). Layout in sw/llm/llm.h; the two must agree.

    python3 -m ref.export --model small --prompt-tokens 1,483,321 --steps 8 -o build/llm/small.img

The image holds the run too (prompt and steps), so one program runs any
model. The scratch area (KV cache, logits) follows the image; the header
gives its size.
"""

import argparse
import hashlib
import pathlib
import struct

import numpy as np

from . import draft
from . import fixed_ops as F
from . import model as M
from .fixed_model import P_FRAC, P_ROW
from .quantize import QMatrix, QModel, quantize

MAGIC = 0x324D4C4C            # "LLM2"
ALIGN = 64
HEADER_WORDS = 48
LAYER_WORDS = 2 + 7 * 3       # rms_att, rms_ffn, then (w, m, e) for wq wk wv wo w1 w2 w3


class Image:
    def __init__(self):
        self.buf = bytearray(4 * HEADER_WORDS)

    def put(self, data: bytes) -> int:
        self.buf += b"\0" * (-len(self.buf) % ALIGN)
        off = len(self.buf)
        self.buf += data
        return off


def i32(a) -> bytes:
    a = np.asarray(a, np.int64)
    assert a.min() >= -(1 << 31) and a.max() < (1 << 32)
    return (a & 0xFFFFFFFF).astype("<u4").tobytes()


def a64(n: int) -> int:
    return -(-n // ALIGN) * ALIGN


def put_matrix(img: Image, mat: QMatrix) -> list[int]:
    """Rows padded to a multiple of 64 bytes (the NPU reads whole beats)."""
    rows, cols = mat.w.shape
    w = np.zeros((rows, a64(cols)), np.int8)
    w[:, :cols] = mat.w
    return [img.put(w.tobytes()), img.put(i32(mat.m)), img.put(i32(mat.e))]


BATCH = 4                     # tokens at a time: NPU + VPU build
VECTORS = 16 * BATCH          # vectors in the scratch area
VEC = 4 * 2560                # bytes each (4 * MAX_HIDDEN)


def scratch_bytes(c: M.Config) -> int:
    """KV cache and its scales, logits, vectors: see sw/llm/model.c."""
    hs = c.dim // c.n_heads
    k = c.n_layers * c.n_kv_heads * c.seq_len * a64(hs)      # int8, head rows padded
    vt = c.n_layers * c.kv_dim * c.seq_len                  # int8
    scales = 4 * a64(4 * c.n_layers * c.seq_len * c.n_kv_heads)
    return a64(k) + a64(vt) + scales + BATCH * a64(4 * c.vocab_size) + VECTORS * VEC


def build(qm: QModel, prompt: list[int], steps: int, all_logits: bool = False, chat: bool = False,
          table: draft.Table | None = None) -> bytes:
    """chat: no prompt yet, but room for one (LLM_CHAT in sw/llm/llm.h). table: to guess tokens with."""
    c = qm.cfg
    n_blocks = len(qm.layers[0].w2)
    assert n_blocks <= 4 and max(c.stop) < 32
    img = Image()
    emb = put_matrix(img, qm.embedding)
    rms_final = img.put(i32(qm.rms_final))
    cos, sin = img.put(i32(qm.rope_cos)), img.put(i32(qm.rope_sin))
    exp2 = img.put(i32(F.EXP2_LUT))
    sig = img.put(i32(F.SIG_LUT))
    prompt_off = img.put(i32([0] * c.seq_len if chat else prompt))
    layers = []
    for L in qm.layers:
        words = [img.put(i32(L.rms_att)), img.put(i32(L.rms_ffn))]
        for mat in (L.wq, L.wk, L.wv, L.wo, L.w1, L.w2[0], L.w3):
            words += put_matrix(img, mat)
        layers.append(words)
    layers_off = img.put(i32(np.array(layers).reshape(-1)))
    w2b = [put_matrix(img, mat) for L in qm.layers for mat in L.w2[1:]]
    w2b_off = img.put(i32(np.array(w2b).reshape(-1))) if w2b else 0
    guesses = [img.put(table.words.astype("<u4").tobytes()), table.bits, table.threshold] if table else [0] * 3
    img.buf += b"\0" * (-len(img.buf) % ALIGN)
    scratch = len(img.buf)

    header = [MAGIC, c.dim, c.hidden_dim, c.n_layers, c.n_heads, c.vocab_size, c.seq_len,
              0 if chat else len(prompt), steps, prompt_off,
              F.LOG2E, F.INV127[0], F.INV127[1], F.RMS_EPS, P_ROW[0], P_ROW[1], P_FRAC,
              F.EXP2_BITS, F.SIG_RANGE, F.SIG_STEP_BITS,
              emb[0], emb[1], emb[2], rms_final, cos, sin, exp2, sig, layers_off,
              scratch, scratch_bytes(c), int(all_logits) | 2 * chat,
              c.n_kv_heads, n_blocks, w2b_off, sum(1 << t for t in c.stop), 0, *guesses] + [0] * 8
    assert len(header) == HEADER_WORDS
    img.buf[:4 * HEADER_WORDS] = struct.pack(f"<{HEADER_WORDS}I", *header)
    return bytes(img.buf)


def fnv1a(h: int, data: bytes) -> int:
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def expected(qm: QModel, prompt: list[int], steps: int, all_logits: bool = False) -> str:
    """What the C program prints: the tokens, and FNV-1a of every logit it
    computes (none for prompt tokens before the last, unless all_logits)."""
    from .fixed_model import FixedModel
    from .run import generate
    net = FixedModel(qm)
    h = [0x811C9DC5]
    fwd = net.forward

    def forward(token, pos):
        logits = fwd(token, pos)
        if all_logits or pos >= len(prompt) - 1:
            h[0] = fnv1a(h[0], logits.astype("<i4").tobytes())
        return logits

    net.forward = forward
    toks = generate(net, prompt, steps)
    return f"T {','.join(map(str, toks))}\nH {h[0]:08x}\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="small")
    p.add_argument("--prompt", help="text (stories15M), or a question (chat models: the chat format is added)")
    p.add_argument("--prompt-tokens", help="comma-separated token ids")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--all-logits", action="store_true", help="logits at prompt positions too")
    p.add_argument("--draft", action="store_true", help="with the table of guesses (random models: made from this run, a quarter wrong)")
    p.add_argument("-o", "--out", type=pathlib.Path, required=True)
    a = p.parse_args()

    qm = quantize(M.get(a.model))
    if a.prompt_tokens:
        prompt = [int(t) for t in a.prompt_tokens.split(",")]
    elif a.prompt and a.model in M.CHAT_MODELS:
        from .chat import turn
        from .tokenizer import BpeTokenizer
        prompt = turn(BpeTokenizer(M.MODELS / a.model / "tokenizer.json"), a.prompt)
    elif a.prompt:
        from .tokenizer import Tokenizer
        prompt = Tokenizer(M.MODELS / "tokenizer.bin", qm.cfg.vocab_size).encode(a.prompt)
    else:
        prompt = [1]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    want = expected(qm, prompt, a.steps, a.all_logits)
    table = None
    if a.draft and a.model.startswith("small"):
        toks = [int(t) for t in want.split()[1].split(",")]
        entries = [(h, (t + 1) % qm.cfg.vocab_size if i % 4 == 1 else t, 255)      # some wrong on purpose
                   for i, (h, t, _) in enumerate(draft.count([(toks, 1, 2)]))]
        table = draft.pack(entries, 10, draft.THRESHOLD)
    elif a.draft:
        table = draft.Table.load(draft.path(a.model))
    data = build(qm, prompt, a.steps, a.all_logits, table=table)
    a.out.write_bytes(data)
    a.out.with_suffix(".expected").write_text(want)
    print(f"{a.out}: {len(data)} bytes, sha256 {hashlib.sha256(data).hexdigest()[:16]}")


if __name__ == "__main__":
    main()
