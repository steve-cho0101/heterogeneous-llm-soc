#!/usr/bin/env python3
"""Run `make check` on a range of random programs and report which seeds fail.

    python3 scripts/run_random.py --prefix rand --start 1 --count 100 -- MEM_LATENCY=30 JITTER=20
    (or: make random N=100 / make urandom N=100)

Arguments after `--` go to make. Each seed's output goes to
build/random/<prefix>_<seed>.log; rerun one with `make check TEST=<prefix>_<seed>`.
With JITTER > 0, each seed also seeds the memory's random latency.
"""

import argparse
import pathlib
import re
import subprocess
import sys


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--prefix", default="rand", help="rand (cached data) or urand (uncached data)")
    p.add_argument("--start", type=int, default=1)
    p.add_argument("--count", type=int, default=20)
    p.add_argument("make_args", nargs="*")
    a = p.parse_args()

    logs = pathlib.Path("build/random")
    logs.mkdir(parents=True, exist_ok=True)
    failed = []
    for seed in range(a.start, a.start + a.count):
        test = f"{a.prefix}_{seed}"
        r = subprocess.run(["make", "--no-print-directory", "check", f"TEST={test}", f"SEED={seed}",
                            *a.make_args],
                           capture_output=True, text=True)
        out = r.stdout + r.stderr
        (logs / f"{test}.log").write_text(out)
        stats = re.search(r"cycles=\d+ retired=\d+ IPC=[\d.]+ flushes=\d+", out)
        if r.returncode == 0:
            print(f"{test}: ok   {stats.group(0) if stats else ''}")
        else:
            reason = next((l for l in out.splitlines() if re.search(r"MISMATCH|Fatal|Error|TIMEOUT", l)), "")
            print(f"{test}: FAIL {reason.strip()}")
            failed.append(seed)

    if failed:
        print(f"{len(failed)} of {a.count} failed: seeds {' '.join(map(str, failed))}")
        sys.exit(1)
    print(f"all {a.count} passed")


if __name__ == "__main__":
    main()
