"""How close the fixed-point model is to the float model.

  free run:      both generate greedily; tokens until the first difference
  teacher-forced: both read the float model's tokens; at each position, does
                 fixed's argmax equal float's, and how large is the logit error
"""

import sys

import numpy as np

from . import model as M
from .fixed_model import FixedModel
from .float_model import FloatModel
from .quantize import quantize
from .run import generate
from .tokenizer import Tokenizer


def stats(w: M.Weights, prompt: list[int], steps: int):
    qm = quantize(w)
    ft = generate(FloatModel(w), prompt, steps)
    xt = generate(FixedModel(qm), prompt, steps)
    same = next((i for i, (a, b) in enumerate(zip(ft, xt)) if a != b), min(len(ft), len(xt)))
    fl, fx = FloatModel(w), FixedModel(qm)
    agree, rel = [], []
    for pos in range(len(ft) - 1):
        a = fl.forward(ft[pos], pos)
        b = fx.forward(ft[pos], pos) / 65536.0
        agree.append(int(np.argmax(a)) == int(np.argmax(b)))
        rel.append(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(a ** 2)))
    gen = len(prompt) - 1                      # first generated position
    return dict(ft=ft, xt=xt, same=same - len(prompt), n=len(ft) - len(prompt),
                agree=float(np.mean(agree[gen:])), rel=float(np.mean(rel)), rel_max=float(np.max(rel)))


def compare(w: M.Weights, prompt: list[int], steps: int, tok: Tokenizer | None) -> dict:
    s = stats(w, prompt, steps)
    print(f"free run: first {s['same']} of {s['n']} generated tokens identical")
    print(f"teacher-forced: argmax agrees at {100 * s['agree']:.1f}% of generated positions; "
          f"logit error (RMS / RMS) mean {100 * s['rel']:.2f}%, max {100 * s['rel_max']:.2f}%")
    if tok:
        for name, t in (("float", s["ft"]), ("fixed", s["xt"])):
            text = b"".join(tok.decode(a, b) for a, b in zip(t, t[1:])).decode("utf-8", "replace")
            print(f"--- {name}:\n{text}")
    sys.stdout.flush()
    return s
