#!/usr/bin/env python3
"""Check a model run against the Python reference and report cycles per token.

    python3 scripts/llm_report.py <sim log> <console output> <expected> [tokenizer.bin | tokenizer.json]

The log has "MARK <pos> <cycle> <counter>=<n> ..." at the start of
each position, "MARK <0x80000000 | pos> ..." where the logit hash (a check,
not the model) starts, and "MARK -1 ..." at the end (sw/llm/model.c). A batch
of prompt tokens, or of a token and guesses, has one mark, at its first position. Prompt
positions without logits have no hash mark: they are prefill, the rest
decode. Cycles per token are given for each, without the hash. The console has the tokens and
logit hash, which must equal the expected file (ref/export.py). With a
tokenizer, the tokens are also printed as text.
"""

import pathlib
import sys


def main() -> None:
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    log, out, want = (open(f).read() for f in sys.argv[1:4])
    # Profile lines (LLM_PROF build): "P <kind> <cycles>"
    prof = [l.split() for l in out.splitlines() if l.startswith("P ")]
    out = "".join(l + "\n" for l in out.splitlines() if not l.startswith("P "))
    marks = []
    for l in log.splitlines():
        if l.startswith("MARK "):
            f = l.split()
            busy = {k: int(v) for k, v in (x.split("=") for x in f[3:])}
            marks.append((int(f[1]), int(f[2]), busy))
    ok = out == want
    print("output matches the reference" if ok else f"MISMATCH\n  sim: {out!r}\n  ref: {want!r}")
    # Spans of model time: from a position's start to its hash (decode) or to
    # the next position (prefill, no logits)
    starts = [m for m in marks if m[0] >= -1]
    spans = [(a, b) for a, b in zip(marks, marks[1:]) if a[0] >= 0]
    n_pos = len(out.split()[1].split(",")) - 1 if out.startswith("T ") else 0
    phases = (("prefill", [s for s in spans if s[1][0] >= -1]),
              ("decode", [s for s in spans if s[1][0] < -1]))
    for name, sp in phases:
        if not sp:
            continue
        # Positions: up to the next start (the last batch: up to the last token)
        if name == "prefill":
            n = sum((b[0] if b[0] >= 0 else n_pos) - a[0] for a, b in sp)
        else:                                # a pass with guesses covers several
            at = [m[0] for m in starts if m[0] >= 0] + [n_pos]
            n = sum(max(1, at[at.index(a[0]) + 1] - a[0]) for a, _ in sp)
        print(f"{name}: {n} positions, {sum(b[1] - a[1] for a, b in sp) / n:.0f} cycles per token"
              + (f", {len(sp)} passes" if name == "decode" and len(sp) < n else ""))
        for k, what in (("npu_busy", "NPU busy"), ("vpu_busy", "VPU busy"), ("both_busy", "both busy"),
                        ("idle", "both idle"), ("npu_beats", "NPU read beats")):
            v = sum(b[2][k] - a[2][k] for a, b in sp) / n
            if v:
                print(f"  {name} {what} {v:.0f}")
    if phases[0][1] and phases[1][1]:        # the prompt, up to its first new token's logits
        print(f"first token: {phases[1][1][0][1][1] - marks[0][1]} cycles")
    if prof and len(marks) >= 2:
        n = n_pos or len(starts) - 1
        total = starts[-1][1] - starts[0][1]
        print("  profile, cycles per token:")
        for _, kind, cyc in sorted(prof, key=lambda p: -int(p[2])):
            print(f"    {kind:<11} {int(cyc) / n:>10.0f}  {100 * int(cyc) / total:5.1f}%")
        rest = total - sum(int(p[2]) for p in prof)
        print(f"    {'other':<11} {rest / n:>10.0f}  {100 * rest / total:5.1f}%")
    if len(sys.argv) == 5 and out.startswith("T "):
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
        from ref.tokenizer import BpeTokenizer, Tokenizer
        path = pathlib.Path(sys.argv[4])
        tok = BpeTokenizer(path) if path.suffix == ".json" else Tokenizer(path)
        ids = [int(t) for t in out.split()[1].split(",")]
        print("text: " + b"".join(tok.decode(a, b) for a, b in zip(ids, ids[1:])).decode("utf-8", "replace"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
