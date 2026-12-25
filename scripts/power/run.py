#!/usr/bin/env python3
"""Energy per token, written to docs/power.md.

    python3 scripts/power/run.py             (make power; about 10 minutes) on DDR4-2400 timing
    python3 scripts/power/run.py --fixed     on the fixed 30-cycle latency, for the comparison in the report
    python3 scripts/power/run.py --report    rewrite docs/power.md from the last runs

The NPU and VPU are measured with and without clock gates.

1. RTL simulation of stories15M ("Once upon a time": 4 prompt tokens as one
   batch, then one generated token), recording the ports of the core, NPU and
   VPU (probe.sv); and the CPU-only program, up to 200K cycles.
2. Replay of each record through the block's gate-level netlist (gatesim.cpp):
   outputs must equal the RTL's every cycle; toggles of every net.
3. OpenROAD's report_power on those toggles, at the core's clock.

Needs the core's netlists from scripts/orfs/run.sh (core_top placed and routed
in build/orfs/core_pnr or core_top). The NPU's and VPU's (buffers as SRAMs) are
built here if missing: about 10 and 25 minutes each.
"""

import json
import pathlib
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import netlist as N

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "build/power"
LIB = OUT / "typical.lib"
PERIOD = 7.65                                  # ns: the core after routing
CPU_WINDOW = (100_000, 200_000)                # inside the first big matvec
PJ_DRAM = (10, 20)                             # per bit: Horowitz, ISSCC 2014 (efficient I/O, ordinary I/O)
PJ_CACHE = 10                                  # per access, same source
PJ_SRAM = 80                                   # per 64-byte row: 8 x his 10 pJ per 8-byte cache access


def orfs(block, d, f):
    return f"build/orfs/{d}/results/nangate45/{block}/base/{f}"


DRAM = "--fixed" not in sys.argv
MEM_ARGS = "+DRAM=ddr4 +DRAM_NS=40" if DRAM else ""
JSON = {(m, g): OUT / f"energy{'_ddr4' if m else ''}{'' if g else '_ungated'}.json" for m in (True, False) for g in (True, False)}
# run.sh leaves layout and synthesis in one folder; core_pnr is a copy kept apart
PNR = "core_pnr" if (ROOT / "build/orfs/core_pnr").exists() else "core_top"
NETS = {  # name: (block, netlist, SPEF)
    "core": ("core_top", orfs("core_top", PNR, "6_final.v"), orfs("core_top", PNR, "6_final.spef")),
    "core_syn": ("core_top", orfs("core_top", "core_top", "1_synth_lec.v"), None),
    "npu": ("npu", orfs("npu", "npu_cg", "1_2_yosys.v"), None),
    "vpu": ("vpu", orfs("vpu", "vpu_cg", "1_2_yosys.v"), None),
    "npu_ng": ("npu", orfs("npu", "npu", "1_2_yosys.v"), None),            # no clock gates
    "vpu_ng": ("vpu", orfs("vpu", "vpu_sram", "1_2_yosys.v"), None),
}


def sh(cmd, **kw):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, shell=isinstance(cmd, str), **kw)
    if r.returncode:
        sys.exit(f"{cmd}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    return r.stdout


def docker(cmd, env=()):
    e = [x for k, v in env for x in ("-e", f"{k}={v}")]
    return sh(["docker", "run", "--rm", "--platform", "linux/amd64", "-v", f"{ROOT}:/work", *e, "openroad/orfs:latest",
               "bash", "-c", "cd /OpenROAD-flow-scripts && source env.sh >/dev/null && " + cmd])


def unit_netlists():
    """NPU, and the VPU at full size with its buffers as black-box SRAMs of 64 rows x 64 bytes."""
    todo = [n for n in ("npu", "vpu", "npu_ng", "vpu_ng") if not (ROOT / NETS[n][1]).exists()]
    if not todo:
        return
    sh([sys.executable, "-c", "import sys, pathlib; sys.path.insert(0, 'scripts'); import synth; "
        "synth.cs.rtl_files = synth.rtl_files; synth.cs.convert(pathlib.Path('build/synth/soc_orfs.v'))"])
    s = (ROOT / "build/synth/soc_orfs.v").read_text()
    i = s.index("module sram (")
    j = s.index("endmodule", i) + len("endmodule")
    s = s[:i] + (pathlib.Path(__file__).parent / "sram_blackbox.v").read_text() + s[j:]
    (ROOT / "build/synth/soc_orfs_sram.v").write_text(s)

    def build(n):
        # Yosys only: ORFS has no layout view of the SRAM for the VPU's next step
        home = NETS[n][1].split("/results/")[0]
        docker(f"cd flow && (make DESIGN_CONFIG=/work/scripts/orfs/config.mk DESIGN_NAME={NETS[n][0]} CLOCK_PERIOD=4.0 "
               f"INFER_CLKGATES={int(not n.endswith('_ng'))} INFER_CLKGATES_MIN_NET_SIZE=8 VERILOG_FILES=/work/build/synth/soc_orfs_sram.v WORK_HOME=/work/{home} synth; "
               f"test -s /work/{NETS[n][1]})")
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(build, todo))


def simulate():
    rtl = ["core/rtl/core_pkg.sv"]
    rtl += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "core/rtl").rglob("*.sv")
                  if "soc" not in p.parts and p.name != "core_pkg.sv")
    rtl += ["rtl/soc_pkg.sv"] + sorted(f"rtl/{p.name}" for p in (ROOT / "rtl").glob("*.sv") if p.name != "soc_pkg.sv")
    sh("rm -rf build/power/sim")
    sh(["verilator", "--binary", "-Wall", "-Wno-UNUSEDSIGNAL", "-Wno-UNUSEDPARAM", "-Wno-BLKSEQ", "-Wno-DECLFILENAME",
        "-Wno-PROCASSINIT", "--timing", "-j", "8", "-O3", "--top-module", "soc_tb", "--Mdir", "build/power/sim", "-o", "Vpower", *rtl,
        "tb/dram.sv", "tb/axi_mem.sv", "tb/soc_tb.sv", "scripts/power/probe.sv", str(ROOT / "scripts/power/probe.cpp")])
    args = ["LLM_MODEL=stories15M", "LLM_STEPS=5"]
    for a in (["LLM_VPU=1"], []):
        sh(["make", "-s", "llm-prep", *args, *a])
    sh(["make", "-s", "build/sw/npu.hex", "build/sw/vpu.hex", "build/llm/soc_test.img"])
    img = re.search(r"IMAGE=(\S+)", sh(["make", "-n", "llm-sim", *args])).group(1)

    def one(name, elf, cycles):
        log = sh(f"PROBE_OUT=build/power/{name} PROBE_CYCLES={cycles} build/power/sim/Vpower "
                 f"{MEM_ARGS} +HEX=build/sw/{elf}.hex +IMAGE={img} +MAX_CYCLES=2000000")
        mem = [(int(m), int(c), {k: int(v) for k, v in (x.split("=") for x in r.split())})
               for m, c, r in re.findall(r"MEM (-?\d+) (\d+) (.*)$", log, re.M)]
        return mem
    def unit_test(u):                          # the unit's own test, all of it
        log = sh(f"PROBE_SKIP=1 PROBE_OUT=build/power/test_{u} PROBE_CYCLES={1 << 40} build/power/sim/Vpower "
                 f"{MEM_ARGS} +HEX=build/sw/{u}.hex +IMAGE=build/llm/soc_test.img +MAX_CYCLES=40000000")
        assert "\nPASS" in log, log[-500:]
    with ThreadPoolExecutor(4) as ex:
        t = [ex.submit(unit_test, u) for u in ("npu", "vpu")]
        [x.result() for x in t]
        a = ex.submit(one, "acc", "llm_vpu", 700_000)
        b = ex.submit(one, "cpu", "llm", CPU_WINDOW[1] + 1)
        return a.result(), b.result()


def replay(job):
    net, rec, win, tag = job
    out = sh([str(OUT / "gatesim"), str(OUT / f"{net}.bin"), str(OUT / rec), *map(str, win), str(OUT / f"{net}_{tag}.cnt")])
    m = re.search(r"sram_rd (\d+) (\d+) sram_wr (\d+) (\d+) mismatch_cycles (\d+) first (-?\d+)", out)
    v = list(map(int, m.groups()))
    # Cycle 0 is before reset: registers may differ
    if v[4] > 1 or (v[4] == 1 and v[5] != 0):
        sys.exit(f"{net} {tag}: the netlist's outputs differ from the RTL's\n{out}")
    return f"{net}_{tag}", v[:4]


def power(name, nl, tags):
    """{(tag, busy): (cycles, internal, switching, leakage, clock group)} in mW"""
    block, path, spef = NETS[name]
    keys, files = [], []
    for t in tags:
        for b, (cyc, tc, hi) in N.read_counts(OUT / f"{name}_{t}.cnt").items():
            if cyc < 100:
                continue
            f = OUT / f"{name}_{t}_{b}.saif"
            N.write_saif(nl, cyc, tc, hi, round(PERIOD * 1000), f)
            keys.append((t, b, cyc))
            files.append(f"/work/{f.relative_to(ROOT)}")
    if nl["srams"]:        # counted apart (PJ_SRAM); the nets they drive keep their recorded activity
        text = re.sub(r"^ +sram_64x512 .*?\);\n", "", (ROOT / path).read_text(), flags=re.S | re.M)
        path = str((OUT / f"{name}_nosram.v").relative_to(ROOT))
        (ROOT / path).write_text(text)
    env = [("TOP", block), ("NETLIST", "/work/" + path), ("SAIFS", " ".join(files)), ("PERIOD", PERIOD)]
    if spef:
        env.append(("SPEF", "/work/" + spef))
    text = docker("openroad -exit /work/scripts/power/power.tcl", env)
    (OUT / f"{name}.power.txt").write_text(text)
    r = {}
    num = r"\s+(\S+)" * 4
    tot = re.findall(rf"^Total{num}", text, re.M)
    clk = re.findall(rf"^Clock{num}", text, re.M)
    assert len(tot) == len(keys), text[-2000:]
    for (t, b, cyc), a, c in zip(keys, tot, clk):
        i, s, l, _ = (1e3 * float(x) for x in a)
        # Clock tree ends that run: flip-flops, a gated one by its share of enabled cycles, and the gates
        tc = N.read_counts(OUT / f"{name}_{t}.cnt")[b][1]
        on = [tc[ck] / 2 / cyc for _, ck, _ in nl["icgs"]]
        sinks = len(nl["icgs"]) + sum(1.0 if f[3] < 0 else on[f[3]] for f in nl["ffs"])
        r[t, b] = dict(cycles=cyc, internal=i, switching=s, leakage=l, total=i + s + l, clock=1e3 * float(c[3]),
                       clock_sw=1e3 * float(c[1]), sinks=float(sinks))
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    unit_netlists()
    if not LIB.exists():
        docker(f"cp flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib /work/{LIB.relative_to(ROOT)}")
    acc, cpu = simulate()
    sh(["clang++", "-O3", "-std=c++17", "-o", str(OUT / "gatesim"), "scripts/power/gatesim.cpp"])
    marks = {m: (c, d) for m, c, d in acc if m != -2}
    start, gen, end = marks[0][0], marks[4][0], marks[(4 | 1 << 31) - (1 << 32)][0]
    nls = {}
    for n, (block, path, _) in NETS.items():
        nls[n] = N.load(block, ROOT / path, LIB)
        N.write_bin(nls[n], OUT / f"{n}.bin")
    pre, dec = (start, gen), (gen, end)
    jobs = [(u + g, f"acc.{p}", w, t) for g in ("", "_ng") for u, p in (("npu", "p1"), ("vpu", "p2")) for w, t in ((pre, "pre"), (dec, "dec"))]
    jobs += [("core", "acc.p0", pre, "pre"), ("core", "acc.p0", dec, "dec"),
            ("core", "cpu.p0", CPU_WINDOW, "cpu"), ("core_syn", "cpu.p0", CPU_WINDOW, "cpu")]
    # The units' own tests (every op, odd shapes, bad commands) must match too
    tests = [(u + g, f"test_{u}.{p}", (0, 1 << 40), "test") for g in ("", "_ng") for u, p in (("npu", "p1"), ("vpu", "p2"))]
    with ThreadPoolExecutor(8) as ex:
        sram = dict(ex.map(replay, tests + jobs))
    with ThreadPoolExecutor(4) as ex:
        P = dict(zip(NETS, ex.map(lambda n: power(n, nls[n], [j[3] for j in jobs if j[0] == n]), NETS)))
    for gated in (True, False):
        u = "" if gated else "_ng"
        pick = lambda d: {n: d[n + u if n in ("npu", "vpu") else n] for n in ("core", "core_syn", "npu", "vpu")}
        report(pick(P), pick(nls), sram, cpu, marks, gated)
    if JSON[True, True].exists():
        document()


def report(P, nls, sram, cpu, marks, gated):
    # What layout adds, from the core (the only block with both): clock tree
    # per flip-flop, wire load on every net's switching power
    c, s = P["core"]["cpu", 1], P["core_syn"]["cpu", 1]
    tree = c["clock"] / len(nls["core"]["ffs"])
    wire = (c["switching"] - clock_switching()) / s["switching"]
    for n in ("npu", "vpu"):
        for v in P[n].values():
            # The gated clocks' own wires (clock_sw) are part of the tree
            v["clock"] = tree * v["sinks"]
            v["total"] = v["internal"] + (v["switching"] - v["clock_sw"]) * wire + v["leakage"] + v["clock"]
    # CPU only: cycles per token from make dram or make results
    if DRAM:
        t = (ROOT / "docs/dram.md").read_text()
        cpu_cycles = 1e6 * float(re.search(r"DDR4-2400, 64 bits \(19.2 GB/s\) \| ([\d.]+)M cycles", t).group(1))
    else:
        t = (ROOT / "docs/results.md").read_text()
        cpu_cycles = 1e3 * float(re.search(r"stories15M \| CPU only \| ([\d,.]+)K", t).group(1).replace(",", ""))
    pj = lambda mw, cyc: mw * 1e-3 * cyc * PERIOD * 1e-9     # joules
    rows = {}
    for tag, n in (("dec", 1), ("pre", 4)):
        cyc = P["core"][tag, 1]["cycles"]
        e = {"cycles": cyc / n, "core": pj(P["core"][tag, 1]["total"], cyc) / n}
        for u in ("npu", "vpu"):
            for b, w in ((1, "busy"), (0, "idle")):
                v = P[u][tag, b]
                e[f"{u} {w}"] = pj(v["total"], v["cycles"]) / n
                e[f"{u} {w} cycles"] = v["cycles"] / n
        e["vpu sram"] = sum(sram[f"vpu_{tag}"]) * PJ_SRAM * 1e-12 / n
        a, b = (marks[0], marks[4]) if tag == "pre" else (marks[4], marks[min(marks)])
        e["bytes"] = sum(b[1][k] - a[1][k] for k in ("rd_b", "wr_b")) / n
        e["bursts"] = sum(b[1][k] - a[1][k] for k in ("rd", "wr")) / n
        e["cache"] = sum(b[1][k] - a[1][k] for k in ("ic", "dc")) / n
        rows[tag] = e
    a, b = (next(m for m in cpu if m[0] == -2 and m[1] == w) for w in CPU_WINDOW)
    f = cpu_cycles / (b[1] - a[1])
    rows["cpu"] = {"cycles": cpu_cycles, "core": pj(c["total"], cpu_cycles),
                   "bytes": f * sum(b[2][k] - a[2][k] for k in ("rd_b", "wr_b")),
                   "bursts": f * sum(b[2][k] - a[2][k] for k in ("rd", "wr")),
                   "cache": f * sum(b[2][k] - a[2][k] for k in ("ic", "dc"))}
    write(P, nls, rows, tree, wire, gated)


def clock_switching():
    """Switching power of the core's clock tree (mW), from the saved report."""
    t = (OUT / "core.power.txt").read_text()
    return 1e3 * float(re.findall(r"^Clock\s+\S+\s+(\S+)", t, re.M)[0])


def write(P, nls, rows, tree, wire, gated):
    d = dict(rows=rows, tree=tree, wire=wire, flops={n: len(v["ffs"]) for n, v in nls.items()},
             gates={n: len(v["icgs"]) for n, v in nls.items()}, power={f"{n} {t} {b}": v for n, p in P.items() for (t, b), v in p.items()})
    JSON[DRAM, gated].write_text(json.dumps(d, indent=1))


def document():
    """docs/power.md, from the last runs: DDR4 with and without clock gates, the fixed latency if there is one"""
    d, before = (json.loads(JSON[True, g].read_text()) for g in (True, False))
    fixed = json.loads(JSON[False, True].read_text()) if JSON[False, True].exists() else None
    uj = 1e6
    units = ("npu busy", "npu idle", "vpu busy", "vpu idle", "vpu sram")
    for x in (d, before, *([fixed] if fixed else [])):
        for e in x["rows"].values():
            e["chip"] = e["core"] + sum(e.get(k, 0) for k in units) + e["cache"] * PJ_CACHE * 1e-12
            e["dram"] = [e["bytes"] * 8 * p * 1e-12 for p in PJ_DRAM]
            e["time"] = e["cycles"] * PERIOD * 1e-9
    rows, pw, pb = d["rows"], d["power"], before["power"]
    cpu, dec, pre, old = rows["cpu"], rows["dec"], rows["pre"], before["rows"]["dec"]

    def f(v):
        return "–" if v is None else f"{v * uj:,.0f}"

    def line(name, get, bold=False, unit="µJ"):
        b = "**" if bold else ""
        cell = lambda v: v if v == "–" else f"{b}{v} {unit}{b}"
        return f"| {b}{name}{b} | " + " | ".join(cell(get(e)) for e in (cpu, old, dec, pre)) + " |"
    with_dram = lambda e: [e["chip"] + x for x in e["dram"]]
    ratio = [a / b for a, b in zip(with_dram(cpu), with_dram(dec))]
    less = [100 * (1 - b / a) for a, b in zip(with_dram(old), with_dram(dec))]
    mw = lambda p, k: f"{p[k]['total']:.0f} mW"

    def state(name, unit, tag):
        return (f"| {name} | {mw(pb, f'{unit} {tag} 1')} | {mw(pw, f'{unit} {tag} 1')} "
                f"| {mw(pb, f'{unit} {tag} 0')} | {mw(pw, f'{unit} {tag} 0')} |")
    burst = lambda e: [e["chip"] + e["bursts"] * 512 * p * 1e-12 for p in PJ_DRAM]
    whole = [a / b for a, b in zip(burst(cpu), burst(dec))]
    compare = ""
    if fixed:
        lines = []
        for name, x in (("Fixed latency, 30 cycles", fixed), ("DDR4-2400", d)):
            c, g = x["rows"]["cpu"], x["rows"]["dec"]
            q = [a / b for a, b in zip(with_dram(c), with_dram(g))]
            lines.append(f"| {name} | {c['chip'] * 1e3:.1f} mJ | {c['chip'] / c['time'] * 1e3:.0f} mW | {g['chip'] * uj:.0f} µJ "
                         f"| {g['chip'] / g['time'] * 1e3:.0f} mW | {c['chip'] / g['chip']:.0f}x | {min(q):.0f}x to {max(q):.0f}x |")
        compare = """## What the memory changes

| Memory | CPU only, on chip | Power | NPU + VPU, on chip | Power | Less energy, on chip | ... with DRAM |
|---|---:|---:|---:|---:|---:|---:|
""" + "\n".join(lines) + """

- The CPU alone waits less on DDR4, so it finishes sooner: its energy falls most.

"""
    share = lambda k: 100 * pw[k]["sinks"] / d["flops"][k.split()[0]]
    text = f"""# Energy per token

Generated by `make power` (scripts/power/run.py). stories15M at {1e3 / PERIOD:.0f} MHz, DDR4-2400 timing, Nangate45, typical corner. **Estimates.**

| Per token | CPU only | NPU + VPU, generated, no clock gates | NPU + VPU, generated | NPU + VPU, prompt (4 at a time) |
|---|---:|---:|---:|---:|
{line("Core", lambda e: f(e["core"]))}
{line("NPU busy", lambda e: f(e.get("npu busy")))}
{line("NPU idle", lambda e: f(e.get("npu idle")))}
{line("VPU busy, with its SRAMs", lambda e: f(e["vpu busy"] + e["vpu sram"] if "vpu busy" in e else None))}
{line("VPU idle", lambda e: f(e.get("vpu idle")))}
{line("Cache accesses", lambda e: f(e["cache"] * PJ_CACHE * 1e-12))}
{line("Total on chip", lambda e: f(e["chip"]), True)}
{line("DRAM (off chip)", lambda e: " to ".join(f(x) for x in e["dram"]))}
{line("Time", lambda e: f"{e['time'] * 1e3:.2f}", unit="ms")}
{line("Average power on chip", lambda e: f"{e['chip'] / e['time'] * 1e3:.0f}", unit="mW")}

- 1,000 µJ = 1 mJ. Energy = power x time. DRAM at 10 to 20 pJ per bit.
- **On chip: {cpu['chip'] / dec['chip']:.0f}x less energy** per generated token than the CPU alone, at {dec['chip'] / dec['time'] / (cpu['chip'] / cpu['time']):.1f}x the power.
- Neither core is clock gated. Gating it would lower both columns, not only the CPU's.
- With DRAM: {min(ratio):.0f}x to {max(ratio):.0f}x less. Both read about the same bytes, so DRAM is now the larger part.
- Counting whole 64-byte DRAM bursts, not the bytes asked for: {min(whole):.0f}x to {max(whole):.0f}x less. The CPU alone reads
  4 bytes at a time and throws the rest of each burst away ({cpu['bursts'] / 1e6:.1f}M bursts a token against {dec['bursts'] / 1e6:.2f}M).
- **Clock gates: {100 * (1 - dec['chip'] / old['chip']):.0f}% less on chip** per generated token, {min(less):.0f} to {max(less):.0f}% less with DRAM. Same cycles.

{compare}## Power by state

| Unit | Busy, no gates | Busy | Idle, no gates | Idle |
|---|---:|---:|---:|---:|
{state("NPU, one token (generation)", "npu", "dec")}
{state("NPU, four tokens (prompt)", "npu", "pre")}
{state("VPU (generation)", "vpu", "dec")}

- Core (placed and routed, not gated): {mw(pw, 'core cpu 1')} running the model, {mw(pw, 'core dec 1')} waiting on the units.
- Gates: {d['gates']['npu']} in the NPU, {d['gates']['vpu']} in the VPU, put in by synthesis from the registers' enables (Yosys `clockgate`,
  groups of 8 or more). No RTL change.
- Clock pins that still run in generation, gates included: {share('npu dec 1'):.0f}% of the NPU's {d['flops']['npu']:,} flip-flops while busy,
  {share('npu dec 0'):.0f}% while idle; VPU {share('vpu dec 1'):.0f}% and {share('vpu dec 0'):.0f}%.

## Method

- **Activity**: the RTL simulation records each block's ports; the block's gate-level netlist replays them, and
  every net's toggles are counted. Its outputs must equal the RTL's in every cycle after reset, or the script stops.
  The units' own tests (`sw/soc_tests`) are replayed and checked the same way.
- **Run**: "Once upon a time": 4 prompt tokens in one batch, then one generated token, complete. CPU only:
  {CPU_WINDOW[1] - CPU_WINDOW[0]:,} cycles inside a matvec, times the cycles per token of [dram.md](dram.md).
- **Power**: OpenROAD `report_power` on those toggles.
- **Layout**: the core is placed and routed. NPU and VPU are synthesized only, so they get what layout added to
  the core: {d['tree'] * 1e3:.2f} µW of clock tree per flip-flop (a gated one: times its
  share of enabled cycles), {d['wire']:.2f}x the switching power.
- **Memories**: 10 pJ per cache access, {PJ_SRAM} pJ per 64-byte row of the VPU's SRAMs, DRAM 10 pJ/bit (efficient I/O) to
  20 pJ/bit, from Horowitz, "Computing's Energy Problem", ISSCC 2014.
- **Not counted**: glitches (the replay has no gate delays; multipliers have the most), the bus, bridges and MMIO,
  the caches' logic, SRAM leakage. The CPU-only chip has no NPU or VPU. The DRAM row
  counts the bytes asked for, which flatters the CPU alone (see the bursts above).
"""
    (ROOT / "docs/power.md").write_text(text)
    print(text)


if __name__ == "__main__":
    if "--report" in sys.argv:
        document()
    else:
        main()
