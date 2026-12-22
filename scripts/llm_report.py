#!/usr/bin/env python3
"""Check a model run against the Python reference and report cycles per token.

    python3 scripts/llm_report.py <sim log> <console output> <expected> [tokenizer.bin]

The log has "MARK <pos> <cycle> <counter>=<n> ..." at the start of
each position, "MARK <0x80000000 | pos> ..." where the logit hash (a check,
not the model) starts, and "MARK -1 ..." at the end (sw/llm/model.c). Cycles
per token are reported with and without the hash. The console has the tokens and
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
    # Position starts (>= 0), hash starts (< -1), the end (-1)
    starts = [m for m in marks if m[0] >= 0 or m[0] == -1]
    if len(starts) >= 2:
        per = [b[1] - a[1] for a, b in zip(starts, starts[1:])]
        n = len(per)
        print(f"{n} positions: {sum(per)} cycles, {sum(per) / n:.0f} per token "
              f"(first {per[0]}, last {per[-1]})")
        hashes = [b[1] - a[1] for a, b in zip(marks, marks[1:]) if a[0] < -1]
        if hashes:
            model = sum(per) - sum(hashes)
            print(f"  without the logit hash (a check): {model / n:.0f} per token; "
                  f"hash {sum(hashes) / n:.0f}")
        # Counters over the model's time (position start to hash start, if timed)
        spans = [(a, b) for a, b in zip(marks, marks[1:]) if a[0] >= 0 and (b[0] < -1 or not hashes)]
        per_tok = {k: sum(b[2][k] - a[2][k] for a, b in spans) / n for k in starts[0][2]}
        for k, what in (("npu_busy", "NPU busy"), ("vpu_busy", "VPU busy"), ("both_busy", "both busy"),
                        ("idle", "both idle (CPU only)"), ("npu_beats", "NPU read beats")):
            if per_tok.get(k):
                print(f"  {what} {per_tok[k]:.0f} {'per token' if k == 'npu_beats' else 'cycles per token'}")
    if prof and len(marks) >= 2:
        n = len(marks) - 1
        total = starts[-1][1] - starts[0][1]
        print("  profile, cycles per token:")
        for _, kind, cyc in sorted(prof, key=lambda p: -int(p[2])):
            print(f"    {kind:<11} {int(cyc) / n:>10.0f}  {100 * int(cyc) / total:5.1f}%")
        rest = total - sum(int(p[2]) for p in prof)
        print(f"    {'other':<11} {rest / n:>10.0f}  {100 * rest / total:5.1f}%")
    if len(sys.argv) == 5 and out.startswith("T "):
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
        from ref.tokenizer import Tokenizer
        tok = Tokenizer(pathlib.Path(sys.argv[4]))
        ids = [int(t) for t in out.split()[1].split(",")]
        print("text: " + b"".join(tok.decode(a, b) for a, b in zip(ids, ids[1:])).decode("utf-8", "replace"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
