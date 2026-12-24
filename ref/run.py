"""Generate with the float or fixed-point model, or compare the two.

    python3 -m ref.run --mode fixed  --prompt "Once upon a time" --steps 64
    python3 -m ref.run --mode float  --prompt "Once upon a time" --steps 64
    python3 -m ref.run --mode compare --steps 64      # tokens and top-1 agreement
    python3 -m ref.run --model small --mode fixed --steps 32 --dump build/ref/small.npz

Greedy decoding as in run.c (-t 0): the prompt is forced token by token, then
argmax; generation stops when the model picks a stop token (stories15M: BOS). --model small has no tokenizer: prompt tokens
are given with --tokens and output is printed as token ids.
"""

import argparse
import pathlib
import sys

import numpy as np

from . import model as M
from .float_model import FloatModel
from .tokenizer import BOS, Tokenizer


def make(mode: str, w: M.Weights):
    if mode == "float":
        return FloatModel(w)
    from .fixed_model import FixedModel
    from .quantize import quantize
    return FixedModel(quantize(w))


def generate(net, prompt: list[int], steps: int, on_token=None) -> list[int]:
    """All tokens, prompt included, up to `steps` positions (run.c's loop)."""
    out = [prompt[0]]
    token = prompt[0]
    for pos in range(min(steps, net.cfg.seq_len)):
        logits = net.forward(token, pos)
        nxt = prompt[pos + 1] if pos < len(prompt) - 1 else int(np.argmax(logits))
        if pos >= len(prompt) - 1 and nxt in net.cfg.stop:
            break
        if on_token:
            on_token(token, nxt)
        out.append(nxt)
        token = nxt
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", default="stories15M")
    p.add_argument("--mode", choices=["float", "fixed", "compare"], default="fixed")
    p.add_argument("--prompt", default="Once upon a time")
    p.add_argument("--tokens", help="prompt as comma-separated token ids (small model)")
    p.add_argument("--steps", type=int, default=64)
    p.add_argument("--dump", type=pathlib.Path, help="fixed mode: save every intermediate vector (.npz)")
    a = p.parse_args()

    w = M.get(a.model)
    tok = Tokenizer(M.MODELS / "tokenizer.bin", w.cfg.vocab_size) if a.model == "stories15M" else None
    if a.tokens:
        prompt = [int(t) for t in a.tokens.split(",")]
    elif tok:
        prompt = tok.encode(a.prompt)
    else:
        prompt = [BOS]

    if a.mode == "compare":
        from .compare import compare
        compare(w, prompt, a.steps, tok)
        return

    net = make(a.mode, w)
    if a.dump:
        net.record = {}

    def show(prev, nxt):
        if tok:
            sys.stdout.buffer.write(tok.decode(prev, nxt))
            sys.stdout.flush()

    toks = generate(net, prompt, a.steps, show if tok else None)
    print() if tok else print(",".join(map(str, toks)))
    if a.dump:
        a.dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.dump, tokens=np.array(toks), **net.record)
        print(f"saved {len(net.record)} vectors to {a.dump}", file=sys.stderr)


if __name__ == "__main__":
    main()
