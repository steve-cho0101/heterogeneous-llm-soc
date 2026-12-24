"""Guessing the next tokens (speculative decoding), so that one pass can check
several: the same integer rules as sw/llm/draft.c.

    python3 -m ref.draft --model stories15M      # build models/draft_<model>.bin (make draft)

A guess comes from the longest match of
  - the text so far: what followed the same last 2 to 6 tokens, most recently
  - a table: the usual next token after the last 1 to 4 tokens
whichever is surer. Guesses go on while the chance that all of them are right
stays above a threshold. Wrong guesses cost time, never change the output.

Table: 2**bits slots of (hash of the tokens, next token | sureness << 16),
open addressing, sureness in 1/256; an empty slot is 0, 0.
"""

import argparse
import collections
import json
import multiprocessing as mp
import os
import random
import struct

if __name__ == "__main__":                  # one thread per process; read when numpy loads
    for _v in ("OPENBLAS_NUM", "OMP_NUM", "MKL_NUM", "VECLIB_MAXIMUM"):
        os.environ[_v + "_THREADS"] = "1"

import numpy as np

from . import model as M

MAX_GUESS = 3                               # with the token itself, a batch of 4
ORDER = 4                                   # tokens the table looks at, at most
OWN = {2: 77, 3: 115, 4: 141, 5: 166, 6: 192}    # sureness of a match in the text, by its length
OWN_MAX = max(OWN)
THRESHOLD = 26                              # /256
BITS = 16                                   # 512 KB, 32K entries: larger ones guess no better


def path(model):
    return M.MODELS / f"draft_{model}.bin"


def hashes(ctx):
    """Of the last 1, 2, .. ORDER tokens."""
    h, out = 0x811C9DC5, []
    for t in reversed(ctx[-ORDER:]):
        h = ((h ^ int(t)) * 0x01000193) & 0xFFFFFFFF
        out.append(h)
    return out


def slot(h, bits):
    return (h ^ (h >> 15)) & ((1 << bits) - 1)


class Table:
    def __init__(self, words: np.ndarray, threshold: int):
        self.words, self.threshold = words, threshold     # uint32 [2 << bits]
        self.bits = (len(words) // 2).bit_length() - 1

    def find(self, h):
        i = slot(h, self.bits)
        while self.words[2 * i + 1]:
            if self.words[2 * i] == h:
                v = int(self.words[2 * i + 1])
                return v & 0xFFFF, v >> 16
            i = (i + 1) & ((1 << self.bits) - 1)
        return None

    def save(self, path):
        path.write_bytes(struct.pack("<2I", self.bits, self.threshold) + self.words.astype("<u4").tobytes())

    @staticmethod
    def load(path):
        d = path.read_bytes()
        return Table(np.frombuffer(d, "<u4", offset=8).copy(), struct.unpack_from("<I", d, 4)[0])


def pack(entries, bits, threshold) -> Table:
    """entries: (hash, token, sureness), most useful first. At most half the slots are used."""
    w = np.zeros(2 << bits, np.uint32)
    seen = set()
    for h, t, p in entries:
        if len(seen) >= 1 << (bits - 1):
            break
        if h in seen:
            continue
        seen.add(h)
        i = slot(h, bits)
        while w[2 * i + 1]:
            i = (i + 1) & ((1 << bits) - 1)
        w[2 * i], w[2 * i + 1] = h, t | p << 16
    return Table(w, threshold)


def count(texts):
    """texts: (tokens, first predicted position, weight). Table entries, most useful first."""
    c = [collections.defaultdict(collections.Counter) for _ in range(ORDER + 1)]
    for toks, first, weight in texts:
        for i in range(max(first, 1), len(toks)):
            for n in range(1, min(ORDER, i) + 1):
                c[n][tuple(toks[i - n:i])][toks[i]] += weight
    out = []
    for n in range(1, ORDER + 1):
        for key, nxt in c[n].items():
            total = sum(nxt.values())
            best, hits = max(nxt.items(), key=lambda kv: (kv[1], -kv[0]))
            if total < 2:
                continue
            p = min(255, 256 * hits // (total + 1))
            if p < 20:
                continue
            # Worth: how many more guesses it gets right than one token less would
            shorter = c[n - 1].get(key[1:]) if n > 1 else None
            worth = hits - (nxt[max(shorter.items(), key=lambda kv: (kv[1], -kv[0]))[0]] if shorter else 0)
            if worth > 0:
                out.append((worth, hashes(key)[-1], best, p))
    out.sort(key=lambda e: (-e[0], e[1]))
    return [e[1:] for e in out]


def own(text, ctx):
    """The most recent longest match (2 to 6 tokens) of ctx's end within text, and its length."""
    best, tok = 1, None
    for j in range(len(text) - 1, 1, -1):       # text[j] would be the guess
        n = 0
        while n < OWN_MAX and n < j and n < len(ctx) and text[j - 1 - n] == ctx[-1 - n]:
            n += 1
        if n > best:
            best, tok = n, text[j]
            if n == OWN_MAX:
                break
    return tok, best


def guess(text, table: Table, limit=MAX_GUESS):
    """The tokens expected after text (at most limit)."""
    ctx, p, out = [int(t) for t in text], 256, []
    while len(out) < limit:
        tok, n = own(text, ctx)
        sure = OWN[n] if tok is not None else 0
        for h in reversed(hashes(ctx)):
            e = table.find(h)
            if e:
                if e[1] > sure:
                    tok, sure = e
                break
        p = p * sure >> 8
        if p < table.threshold:
            break
        out.append(int(tok))
        ctx.append(int(tok))
    return out


def passes(tokens, n_prompt, steps, table: Table):
    """Tokens each pass keeps when generating tokens[n_prompt:]; steps: positions run, as in run.generate."""
    pos, kept = n_prompt - 1, []
    while pos < min(steps, len(tokens)):
        g = guess(tokens[:pos + 1], table, min(MAX_GUESS, steps - pos - 1))
        n = 0
        while n < len(g) and pos + 1 + n < len(tokens) and tokens[pos + 1 + n] == g[n]:
            n += 1
        kept.append((1 + len(g), min(n + 1, len(tokens) - pos)))
        pos += n + 1
    return kept


# ---------------------------------------------------------------------------
# Building a table: public text plus the model's own answers to prompts from it
# ---------------------------------------------------------------------------
HELD_OUT = 60                               # prompts whose text never enters the table: they test it


def sources(model):
    """(prompts, texts), shuffled; texts[i] belongs to prompts[i]."""
    if model == "stories15M":
        all_ = (M.MODELS / "text/tinystories.txt").read_text("utf8", "ignore").split("<|endoftext|>")
        texts = [s.strip() for s in all_ if len(s) > 200]
        rnd = random.Random(1)
        pairs = [(" ".join(s.split()[:rnd.randint(3, 12)]), s) for s in texts]
    else:
        rows = [json.loads(line) for line in open(M.MODELS / "text/dolly.jsonl", encoding="utf8")]
        pairs = [((r["instruction"] + "\n" + r["context"]).strip(), r["response"]) for r in rows]
        pairs = [p for p in pairs if len(p[0]) < 700]
    pairs = list(dict(pairs).items())       # each prompt once
    random.Random(2).shuffle(pairs)
    held = tuple(p for p, _ in pairs[:HELD_OUT])
    if model == "stories15M":               # other copies of a held-out story
        pairs = pairs[:HELD_OUT] + [p for p in pairs[HELD_OUT:] if not p[1].startswith(held)]
    return pairs


def _start(model):
    global net, tok
    from .run import make
    from .tokenizer import BpeTokenizer, Tokenizer
    net = make("fixed", M.get(model))
    qm = net.qm                             # weights as float32 now, so that the processes share them
    for m in [qm.embedding] + [m for L in qm.layers for m in (L.wq, L.wk, L.wv, L.wo, L.w1, *L.w2, L.w3)]:
        m.f
    tok = (Tokenizer(M.MODELS / "tokenizer.bin", net.cfg.vocab_size) if model == "stories15M"
           else BpeTokenizer(M.MODELS / model / "tokenizer.json"))


def _answer(prompt):
    """Prompt length and all tokens of a greedy run."""
    from .chat import BRIEF, turn
    from .run import generate
    ids = tok.encode(prompt) if net.cfg.vocab_size == 32000 else turn(tok, prompt, system=BRIEF)
    return len(ids), generate(net, ids, min(net.cfg.seq_len, len(ids) + 160))


def _encode(text):
    return list(tok.encode(text))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", choices=["stories15M", *M.CHAT_MODELS], required=True)
    p.add_argument("--answers", type=int, default=240, help="prompts the model answers, held-out ones included")
    p.add_argument("--texts", type=int, default=12000)
    p.add_argument("--jobs", type=int, default=max(1, (mp.cpu_count() or 2) - 4))
    a = p.parse_args()
    pairs = sources(a.model)
    _start(a.model)
    with mp.get_context("fork").Pool(a.jobs) as pool:
        texts = pool.map(_encode, [t for _, t in pairs[HELD_OUT:HELD_OUT + a.texts]], chunksize=50)
        runs = pool.map(_answer, [q for q, _ in pairs[:a.answers]], chunksize=1)
    entries = count([(t, 1, 1) for t in texts] + [(t, k, 3) for k, t in runs[HELD_OUT:]])
    table = pack(entries, BITS, THRESHOLD)
    table.save(path(a.model))
    kept = [n for k, t in runs[:HELD_OUT] for _, n in passes(t, k, len(t) - 1, table)]
    print(f"{path(a.model).name}: {min(len(entries), 1 << (BITS - 1))} of {len(entries)} entries, {8 << BITS >> 10} KB; "
          f"{sum(kept) / len(kept):.2f} tokens per pass on {HELD_OUT} held-out prompts")


if __name__ == "__main__":
    main()
