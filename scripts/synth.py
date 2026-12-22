#!/usr/bin/env python3
"""Synthesize the SoC's blocks with Yosys to generic gates (make synth).

    python3 scripts/synth.py [--only npu word_axi]     (make synth)
    python3 scripts/synth.py --only vpu                 (hours: see below)

The flow is the core's (core/scripts/synth.py, imported): sv2v, then Yosys
per block, flattened; area (cells) and depth (gate levels, Kogge-Stone
adders, delay mapping). An array of 1 Kbit or more with one read and one
write port counts as SRAM bits. Cells are generic gates, muxes and
flip-flops, one each: relative area, not a cell library. Output in
build/synth/; a markdown table on stdout.

The VPU runs only when asked for: its byte buffers are read at a variable
index by every lane (and written 64 bytes at once), so they become wide
muxes, not SRAM. At MAX_N 64 the front end alone takes about 40 minutes.
"""

import argparse
import concurrent.futures as cf
import importlib.util
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("core_synth", ROOT / "core" / "scripts" / "synth.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)
cs.OUT = ROOT / "build" / "synth"

# (label, module, params), as soc_top instantiates them
BLOCKS = [
    ("npu (4 x 16 PEs, 1 KiB x, 64-beat read FIFO)", "npu", {}),
    ("cmd_queue (64 words)", "cmd_queue", {}),
    ("copy_engine (with its cmd_queue)", "copy_engine", {}),
    ("mmio", "mmio", {}),
    ("axi_arbiter (6 masters)", "axi_arbiter", {"N": 6}),
    ("uc_demux", "uc_demux", {}),
    ("word_axi (uncached bridge)", "word_axi", {}),
    ("line_axi (cache bridge)", "line_axi", {}),
]
SLOW = [("vpu, MAX_N 64 (buffers 384 B)", "vpu", {"MAX_N": 64})]


def rtl_files() -> list:
    core = ROOT / "core" / "rtl"
    rest = sorted(p for p in core.rglob("*.sv") if "soc" not in p.parts and p.name != "core_pkg.sv")
    rest += sorted(p for p in (ROOT / "rtl").glob("*.sv") if p.name != "soc_pkg.sv")
    return [core / "core_pkg.sv", ROOT / "rtl" / "soc_pkg.sv"] + rest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cs.rtl_files = rtl_files
    cs.OUT.mkdir(parents=True, exist_ok=True)
    src = cs.OUT / "soc.v"
    cs.convert(src)
    blocks = [b for b in BLOCKS if not args.only or b[1] in args.only]
    blocks += [b for b in SLOW if args.only and b[1] in args.only]
    with cf.ThreadPoolExecutor(args.jobs) as ex:
        res = list(ex.map(lambda b: cs.run(src, *b), blocks))
    print(cs.table(list(zip([b[0] for b in blocks], res))))


if __name__ == "__main__":
    main()
