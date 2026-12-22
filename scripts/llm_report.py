#!/usr/bin/env python3
"""Check a model run against the Python reference and report cycles per token.

    python3 scripts/llm_report.py <sim log> <console output> <expected> [tokenizer.bin]

The log has "MARK <pos> <cycle> npu_busy=<cycles>" at the start of each
position and "MARK -1 ..." at the end (sw/llm/model.c); the console has the tokens and
logit hash, which must equal the expected file (ref/export.py). With a
tokenizer, the tokens are also printed as text.
"""

import pathlib
import sys


def main() -> None:
    if len(sys.argv) not in (4, 5):
        sys.exit(__doc__)
    log, out, want = (open(f).read() for f in sys.argv[1:4])
    marks = []
    for l in log.splitlines():
        if l.startswith("MARK "):
            f = l.split()
            busy = int(f[3].split("=")[1]) if len(f) > 3 else 0
            marks.append((int(f[1]), int(f[2]), busy))
    ok = out == want
    print("output matches the reference" if ok else f"MISMATCH\n  sim: {out!r}\n  ref: {want!r}")
    if len(marks) >= 2:
        per = [b[1] - a[1] for a, b in zip(marks, marks[1:])]
        print(f"{len(per)} positions: {sum(per)} cycles, {sum(per) / len(per):.0f} per token "
              f"(first {per[0]}, last {per[-1]})")
        npu = (marks[-1][2] - marks[0][2]) / len(per)
        if npu:
            print(f"  NPU busy {npu:.0f} cycles per token ({100 * npu * len(per) / sum(per):.1f}%)")
    if len(sys.argv) == 5 and out.startswith("T "):
        sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
        from ref.tokenizer import Tokenizer
        tok = Tokenizer(pathlib.Path(sys.argv[4]))
        ids = [int(t) for t in out.split()[1].split(",")]
        print("text: " + b"".join(tok.decode(a, b) for a, b in zip(ids, ids[1:])).decode("utf-8", "replace"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
