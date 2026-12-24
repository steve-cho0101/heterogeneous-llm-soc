#!/usr/bin/env python3
"""Test the FPGA wrapper in simulation (make f2-test): clock ratios, slow and
stalling DDR, the SoC's own tests, the model with every logit checked, a chat.

Each run is the host program against the simulated shell: memory test, image
read back, output equal to the reference.
"""

import os
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
LLM, SW, OUT = ROOT / "build/llm", ROOT / "build/sw", ROOT / "build/f2"
DIVS = ("20.0", "8.0", "4.0", "2.5", "13.5")        # 50, 125, 250, 400, 74 MHz
SLOW = "+DDR_LATENCY=200 +DDR_JITTER=100 +DDR_STALL=60"
# Stop the SoC here, with requests in flight: clearing its scratch area (writes), then in the first tokens
RESTARTS = (30000, 73000, 76000, 79000, 82000)
FAST = "+DDR_LATENCY=5 +DDR_JITTER=0 +DDR_STALL=0"


def make(*args):
    r = subprocess.run(["make", "-s", *args], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout + r.stderr)
    return r.stdout.strip()


def run(job):
    name, div, sim, opts, prog, image, want, stdin = job
    log = OUT / (name.replace(" ", "_") + ".log")
    out = OUT / (name.replace(" ", "_") + ".out")
    t0 = time.time()
    r = subprocess.run([bins[div], "-v", "-c", out, *opts, SW / f"{prog}.hex", image], input=stdin,
                       env={**os.environ, "F2_SIM": sim}, capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr)
    ok = r.returncode == 0 and r.stdout.endswith("PASS\n") and ("-m" not in opts or "memory test: ok" in r.stderr)
    if want is not None:
        ok = ok and out.read_text() == want
    return f"{name} ({time.time() - t0:.0f} s)", ok, (r.stdout + r.stderr)[-400:]


def fifo(periods):
    """The clock-crossing FIFO alone (fifo_tb.sv)."""
    wr, rd = periods
    d = OUT / f"fifo_{wr}_{rd}"
    r = subprocess.run(["verilator", "--binary", "--timing", "-Wno-fatal", "--timescale", "1ns/1ps", "--top-module", "fifo_tb",
                        f"-GWR_NS={wr}", f"-GRD_NS={rd}", "--Mdir", d, "fpga/rtl/async_fifo.sv", "fpga/rtl/skid.sv",
                        "fpga/sim/fifo_tb.sv"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode == 0:
        r = subprocess.run([d / "Vfifo_tb"], capture_output=True, text=True)
    return f"fifo {wr} ns to {rd} ns", r.returncode == 0 and "ok:" in r.stdout, (r.stdout + r.stderr)[-400:]


OUT.mkdir(parents=True, exist_ok=True)
with ThreadPoolExecutor(2) as ex:
    bins = dict(zip(DIVS, ex.map(lambda d: make("f2-bin", f"SOC_DIV={d}").splitlines()[-1], DIVS)))
bins = {d: str(ROOT / b) for d, b in bins.items()}
tests = sorted(p.stem for p in (ROOT / "sw/soc_tests").glob("*.c"))
make("build/sw/llm_vpu.hex", "build/sw/llm_demo.hex", "build/llm/soc_test.img", *(f"build/sw/{t}.hex" for t in tests))
images = {}
for m in ("small", "small_chat"):
    img = f"build/llm/f2_{m}.img"
    subprocess.run([sys.executable, "-m", "ref.export", "--model", m, "--steps", "12", "-o", img, "--all-logits",
                    "--prompt-tokens", "1,483,321,351,77,12"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    images[m] = (ROOT / img, (ROOT / img).with_suffix(".expected").read_text())

jobs = []
for t in tests:
    for div, sim in (("20.0", ""), ("8.0", SLOW)):
        jobs.append((f"{t} {div}{' slow DDR' if sim else ''}", div, sim, ["-z", str(16 << 20)], t, LLM / "soc_test.img", None, None))
for m, (img, want) in images.items():
    for div in DIVS:
        for what, sim, opts in (("", "", ["-m"]), (" slow DDR", SLOW, []), (" fast DDR", FAST, []), (" half clock", "", ["-2"]),
                                 *((f" restart at cycle {c}", SLOW, ["-k", str(int(c * float(div) / 1000))])
                                   for c in RESTARTS)):
            jobs.append((f"{m} {div}{what}", div, sim, opts, "llm_vpu", img, want, None))

bad = 0
with ThreadPoolExecutor(max(2, (os.cpu_count() or 4) * 2 // 3)) as ex:
    fifos = [(4.0, 20.0), (20.0, 4.0), (4.0, 4.0), (4.0, 3.9), (8.0, 4.0), (4.0, 8.0), (4.0, 2.5), (13.5, 4.0)]
    results = [ex.submit(fifo, f) for f in fifos] + [ex.submit(run, j) for j in jobs]
    for name, ok, tail in (r.result() for r in results):
        bad += not ok
        print(("ok    " if ok else "FAIL  ") + name + ("" if ok else "\n" + tail), flush=True)
print(f"{len(results) - bad} of {len(results)} pass")
sys.exit(bad != 0)
