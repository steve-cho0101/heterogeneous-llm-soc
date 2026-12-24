#!/usr/bin/env python3
"""Type a prompt and watch the simulated SoC write the rest (make demo).

    python3 scripts/demo.py <simulator> <llm_demo.hex> <steps>

The RTL (core, NPU, VPU) runs stories15M; each token is printed when the core
writes it to its console. Steps counts tokens, prompt included. The program is
the one of make llm-sim without the logit hash; the tokens are compared with the
Python reference afterwards. $PROMPT: run that one and exit.
"""

import os
import pathlib
import pty
import re
import signal
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from ref import draft, export, model as M                          # noqa: E402
from ref.fixed_model import FixedModel                      # noqa: E402
from ref.run import generate                                # noqa: E402
from ref.tokenizer import Tokenizer                         # noqa: E402

CLOCK = 130.8e6                         # the core's, placed and routed (README, Clock and area)
TTY = sys.stdout.isatty()


def style(code, s):
    return f"\033[{code}m{s}\033[0m" if TTY else s


def sim_lines(cmd, stdin=subprocess.DEVNULL):
    """The simulator's output by line, as it comes (on a pipe it would be held back)."""
    parent, child = pty.openpty()
    p = subprocess.Popen(cmd, stdin=stdin, stdout=child, stderr=child)
    os.close(child)
    buf = b""
    try:
        while True:
            try:
                data = os.read(parent, 4096)
            except OSError:             # Linux: the other end closed
                break
            if not data:
                break
            *lines, buf = (buf + data).split(b"\n")
            yield from (l.decode("utf-8", "replace").rstrip("\r") for l in lines)
    finally:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
        p.wait()
        os.close(parent)


def guesses(model):
    """The model's table of guesses, if `make draft` built it."""
    p = draft.path(model)
    return draft.Table.load(p) if p.exists() else None


def story(sim, hexf, qm, tok, text, steps):
    prompt = tok.encode(text)
    if len(prompt) >= steps:
        print(f"The prompt is {len(prompt)} tokens; STEPS={steps} leaves no room (at most {qm.cfg.seq_len}).")
        return False
    with tempfile.TemporaryDirectory() as d:
        img = pathlib.Path(d) / "demo.img"
        img.write_bytes(export.build(qm, prompt, steps, table=guesses("stories15M")))
        console, shown, marks, log = "", 0, [], []
        out = sys.stdout.buffer
        print("\n" + style("2", text), end="", flush=True)
        t0 = time.time()
        for line in sim_lines([sim, f"+HEX={hexf}", f"+IMAGE={img}", "+MAX_CYCLES=1000000000"]):
            log.append(line)
            # A mark follows the console text on its line: "...,263MARK 7 <cycle> <counters>"
            before, mark, rest = line.partition("MARK ")
            if mark:
                f = rest.split()
                marks.append((int(f[0]), int(f[1]), {k: int(v) for k, v in (x.split("=") for x in f[2:])}))
                console += before
            elif re.fullmatch(r"[\d,]+", line):
                console += line
            toks = [int(t) for t in console.removeprefix("T ").split(",") if t] if console.startswith("T ") else []
            for i in range(max(shown, len(prompt)), len(toks)):
                if toks[i] != 1:        # 1: the model ended the story
                    out.write(tok.decode(toks[i - 1], toks[i]))
                    out.flush()
            shown = len(toks)
        wall = time.time() - t0
    print("\n")
    if "PASS" not in log:
        print("\n".join(log[-5:]))
        return False

    want = generate(FixedModel(qm), prompt, steps)
    ok = toks == want
    dec = [(a, b) for a, b in zip(marks, marks[1:]) if a[0] >= 0 and b[0] < -1]
    n, cyc = len(toks) - len(prompt) + (len(toks) <= steps), sum(b[1] - a[1] for a, b in dec)
    busy = {k: sum(b[2][k] - a[2][k] for a, b in dec) / cyc for k in ("npu_busy", "vpu_busy")}
    first = dec[0][1][1] - marks[0][1]
    print(style("1" if ok else "31", "Tokens match the Python reference." if ok else "MISMATCH with the Python reference."))
    print(f"  prompt         {len(prompt)} tokens, first new token after {first / CLOCK * 1e3:.1f} ms at {CLOCK / 1e6:.0f} MHz")
    print(f"  generated      {n} tokens, {cyc / n / 1e3:.1f}K cycles each: {CLOCK * n / cyc:.0f} tokens/s at {CLOCK / 1e6:.0f} MHz"
          + (f", {n / len(dec):.2f} per pass" if len(dec) < n else ""))
    print(f"  units busy     NPU {100 * busy['npu_busy']:.0f}%, VPU {100 * busy['vpu_busy']:.0f}%")
    print(f"  simulation     {wall:.0f} s here, {len(toks) / wall:.1f} tokens/s")
    return ok


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sim, hexf, steps = sys.argv[1], sys.argv[2], int(sys.argv[3])
    qm = export.quantize(M.get("stories15M"))
    tok = Tokenizer(M.MODELS / "tokenizer.bin", qm.cfg.vocab_size)
    steps = min(steps, qm.cfg.seq_len)
    if os.environ.get("PROMPT"):
        sys.exit(0 if story(sim, hexf, qm, tok, os.environ["PROMPT"], steps) else 1)
    print(f"stories15M on the simulated SoC, up to {steps} tokens with the prompt. It continues children's stories.")
    print("Start one (an empty line ends):")
    while True:
        try:
            text = input("\n> ").strip()
        except EOFError:
            text = ""
        if not text:
            return
        story(sim, hexf, qm, tok, text, steps)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
