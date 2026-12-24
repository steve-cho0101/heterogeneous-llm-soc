#!/usr/bin/env python3
"""Energy per token, written to docs/power.md.

    python3 scripts/power/run.py             (make power; about 8 minutes)
    python3 scripts/power/run.py --report    rewrite docs/power.md from the last run

1. RTL simulation of stories15M ("Once upon a time": 4 prompt tokens as one
   batch, then one generated token), recording the ports of the core, NPU and
   VPU (probe.sv); and the CPU-only program, up to 200K cycles.
2. Replay of each record through the block's gate-level netlist (gatesim.cpp):
   outputs must equal the RTL's every cycle; toggles of every net.
3. OpenROAD's report_power on those toggles, at the core's clock.

Needs the netlists of scripts/orfs/run.sh (core_top placed and routed in
build/orfs/core_pnr or core_top, npu, and the VPU with SRAM buffers in build/orfs/vpu_sram:
this script builds the last one if missing, 25 minutes).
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


# run.sh leaves layout and synthesis in one folder; core_pnr is a copy kept apart
PNR = "core_pnr" if (ROOT / "build/orfs/core_pnr").exists() else "core_top"
NETS = {  # name: (block, netlist, SPEF)
    "core": ("core_top", orfs("core_top", PNR, "6_final.v"), orfs("core_top", PNR, "6_final.spef")),
    "core_syn": ("core_top", orfs("core_top", "core_top", "1_synth_lec.v"), None),
    "npu": ("npu", orfs("npu", "npu", "1_synth_lec.v"), None),
    "vpu": ("vpu", orfs("vpu", "vpu_sram", "1_2_yosys.v"), None),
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


def vpu_netlist():
    """The VPU at full size, its buffers as black-box SRAMs of 64 rows x 64 bytes."""
    if (ROOT / NETS["vpu"][1]).exists():
        return
    sh([sys.executable, "-c", "import sys, pathlib; sys.path.insert(0, 'scripts'); import synth; "
        "synth.cs.rtl_files = synth.rtl_files; synth.cs.convert(pathlib.Path('build/synth/soc_orfs.v'))"])
    s = (ROOT / "build/synth/soc_orfs.v").read_text()
    i = s.index("module sram (")
    j = s.index("endmodule", i) + len("endmodule")
    s = s[:i] + (pathlib.Path(__file__).parent / "sram_blackbox.v").read_text() + s[j:]
    (ROOT / "build/synth/soc_orfs_sram.v").write_text(s)
    # Yosys only: ORFS has no layout view of the SRAM for its next step
    docker("cd flow && (make DESIGN_CONFIG=/work/scripts/orfs/config.mk DESIGN_NAME=vpu CLOCK_PERIOD=4.0 "
           "VERILOG_FILES=/work/build/synth/soc_orfs_sram.v WORK_HOME=/work/build/orfs/vpu_sram synth; "
           f"test -s /work/{NETS['vpu'][1]})")


def simulate():
    rtl = ["core/rtl/core_pkg.sv"]
    rtl += sorted(str(p.relative_to(ROOT)) for p in (ROOT / "core/rtl").rglob("*.sv")
                  if "soc" not in p.parts and p.name != "core_pkg.sv")
    rtl += ["rtl/soc_pkg.sv"] + sorted(f"rtl/{p.name}" for p in (ROOT / "rtl").glob("*.sv") if p.name != "soc_pkg.sv")
    sh("rm -rf build/power/sim")
    sh(["verilator", "--binary", "-Wall", "-Wno-UNUSEDSIGNAL", "-Wno-UNUSEDPARAM", "-Wno-BLKSEQ", "-Wno-DECLFILENAME",
        "-Wno-PROCASSINIT", "--timing", "-j", "8", "-O3", "--top-module", "soc_tb", "--Mdir", "build/power/sim", "-o", "Vpower", *rtl,
        "tb/axi_mem.sv", "tb/soc_tb.sv", "scripts/power/probe.sv", str(ROOT / "scripts/power/probe.cpp")])
    args = ["LLM_MODEL=stories15M", "LLM_STEPS=5"]
    for a in (["LLM_VPU=1"], []):
        sh(["make", "-s", "llm-prep", *args, *a])
    img = re.search(r"IMAGE=(\S+)", sh(["make", "-n", "llm-sim", *args])).group(1)

    def one(name, elf, cycles):
        log = sh(f"PROBE_OUT=build/power/{name} PROBE_CYCLES={cycles} build/power/sim/Vpower "
                 f"+HEX=build/sw/{elf}.hex +IMAGE={img} +MAX_CYCLES=2000000")
        mem = [(int(m), int(c), {k: int(v) for k, v in (x.split("=") for x in r.split())})
               for m, c, r in re.findall(r"^MEM (-?\d+) (\d+) (.*)$", log, re.M)]
        return mem
    with ThreadPoolExecutor(2) as ex:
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
        r[t, b] = dict(cycles=cyc, internal=i, switching=s, leakage=l, total=i + s + l, clock=1e3 * float(c[3]))
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    vpu_netlist()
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
    jobs = [("npu", "acc.p1", pre, "pre"), ("npu", "acc.p1", dec, "dec"),
            ("vpu", "acc.p2", pre, "pre"), ("vpu", "acc.p2", dec, "dec"),
            ("core", "acc.p0", pre, "pre"), ("core", "acc.p0", dec, "dec"),
            ("core", "cpu.p0", CPU_WINDOW, "cpu"), ("core_syn", "cpu.p0", CPU_WINDOW, "cpu")]
    with ThreadPoolExecutor(6) as ex:
        sram = dict(ex.map(replay, jobs))
    with ThreadPoolExecutor(4) as ex:
        P = dict(zip(NETS, ex.map(lambda n: power(n, nls[n], [j[3] for j in jobs if j[0] == n]), NETS)))
    report(P, nls, sram, acc, cpu, marks, start, gen, end)


def report(P, nls, sram, acc, cpu, marks, start, gen, end):
    # What layout adds, from the core (the only block with both): clock tree
    # per flip-flop, wire load on every net's switching power
    c, s = P["core"]["cpu", 1], P["core_syn"]["cpu", 1]
    tree = c["clock"] / len(nls["core"]["ffs"])
    wire = (c["switching"] - clock_switching()) / s["switching"]
    for n in ("npu", "vpu"):
        for v in P[n].values():
            v["clock"] = tree * len(nls[n]["ffs"])
            v["total"] = v["internal"] + v["switching"] * wire + v["leakage"] + v["clock"]
            # clocks of every flip-flop stopped: what idle would cost with a clock gate
            v["gated"] = v["leakage"]
    # CPU only: cycles per token from docs/results.md (make results)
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
            e[f"{u} idle gated"] = pj(P[u][tag, 0]["gated"], P[u][tag, 0]["cycles"]) / n
        e["vpu sram"] = sum(sram[f"vpu_{tag}"]) * PJ_SRAM * 1e-12 / n
        a, b = (marks[0], marks[4]) if tag == "pre" else (marks[4], marks[min(marks)])
        e["bytes"] = sum(b[1][k] - a[1][k] for k in ("rd_b", "wr_b")) / n
        e["cache"] = sum(b[1][k] - a[1][k] for k in ("ic", "dc")) / n
        rows[tag] = e
    a, b = (next(m for m in cpu if m[0] == -2 and m[1] == w) for w in CPU_WINDOW)
    f = cpu_cycles / (b[1] - a[1])
    rows["cpu"] = {"cycles": cpu_cycles, "core": pj(c["total"], cpu_cycles),
                   "bytes": f * sum(b[2][k] - a[2][k] for k in ("rd_b", "wr_b")),
                   "cache": f * sum(b[2][k] - a[2][k] for k in ("ic", "dc"))}
    write(P, nls, rows, tree, wire)


def clock_switching():
    """Switching power of the core's clock tree (mW), from the saved report."""
    t = (OUT / "core.power.txt").read_text()
    return 1e3 * float(re.findall(r"^Clock\s+\S+\s+(\S+)", t, re.M)[0])


def write(P, nls, rows, tree, wire):
    tc = N.read_counts(OUT / "npu_dec.cnt")[1][1]
    still = sum(all(tc[x] == 0 for x in (q, qn) if x >= 0) for _, q, qn in nls["npu"]["ffs"])
    d = dict(rows=rows, tree=tree, wire=wire, still=still, flops={n: len(v["ffs"]) for n, v in nls.items()},
             power={f"{n} {t} {b}": v for n, p in P.items() for (t, b), v in p.items()})
    (OUT / "energy.json").write_text(json.dumps(d, indent=1))
    document(d)


def document(d):
    """docs/power.md, from build/power/energy.json"""
    rows, pw, uj = d["rows"], d["power"], 1e6
    units = ("npu busy", "npu idle", "vpu busy", "vpu idle", "vpu sram")
    for e in rows.values():
        e["chip"] = e["core"] + sum(e.get(k, 0) for k in units) + e["cache"] * PJ_CACHE * 1e-12
        e["dram"] = [e["bytes"] * 8 * p * 1e-12 for p in PJ_DRAM]
        e["time"] = e["cycles"] * PERIOD * 1e-9
    cpu, dec, pre = rows["cpu"], rows["dec"], rows["pre"]

    def f(v):
        return "–" if v is None else f"{v * uj:,.0f}"

    def line(name, get, bold=False, unit="µJ"):
        b = "**" if bold else ""
        cell = lambda v: v if v == "–" else f"{b}{v} {unit}{b}"
        return f"| {b}{name}{b} | " + " | ".join(cell(get(e)) for e in (cpu, dec, pre)) + " |"
    ratio = [(cpu["chip"] + c) / (dec["chip"] + a) for c, a in zip(cpu["dram"], dec["dram"])]
    # Savings of clock gates, generated token: the clock of a flip-flop is its
    # own clock pin (internal power, unit idle) and its share of the tree
    idle = sum(dec[f"{u} idle"] - dec[f"{u} idle gated"] for u in ("npu", "vpu"))
    per_ff = pw["npu dec 0"]["internal"] / d["flops"]["npu"] + d["tree"]
    bank = d["still"] * per_ff * 1e-3 * dec["npu busy cycles"] * PERIOD * 1e-9
    npu = pw["npu dec 1"]
    clock = (pw["npu dec 0"]["internal"] + npu["clock"]) / npu["total"]
    mw = lambda k: f"{pw[k]['total']:.0f} mW"
    text = f"""# Energy per token

Generated by `make power` (scripts/power/run.py). stories15M at {1e3 / PERIOD:.0f} MHz, Nangate45, typical corner. **Estimates.**

| Per token | CPU only | NPU + VPU, generated token | NPU + VPU, prompt token (4 at a time) |
|---|---:|---:|---:|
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
- With DRAM: {min(ratio):.0f}x to {max(ratio):.0f}x less. Both read about the same bytes, so DRAM is now the larger part.

## Power by state

| Block | Busy | Idle |
|---|---:|---:|
| Core (placed and routed) | {mw('core cpu 1')}, running the model | {mw('core dec 1')}, waiting on the units |
| NPU, one token (generation) | {mw('npu dec 1')} | {mw('npu dec 0')} |
| NPU, four tokens (prompt) | {mw('npu pre 1')} | {mw('npu pre 0')} |
| VPU (generation) | {mw('vpu dec 1')} | {mw('vpu dec 0')} |

- No block gates its clock: an idle NPU uses {100 * pw['npu dec 0']['total'] / npu['total']:.0f}% of its busy power.
- Clocking the flip-flops is {100 * clock:.0f}% of the NPU's power while generating. {100 * d['still'] / d['flops']['npu']:.0f}% of them never
  change in that time (mostly the three unused banks).
- Clock gates, best case for a generated token: idle units {f(idle)} µJ, the NPU's unchanging
  flip-flops {f(bank)} µJ: **{f(dec['chip'])} -> {f(dec['chip'] - idle - bank)} µJ** on chip. Estimate, not built.

## Method

- **Activity**: the RTL simulation records each block's ports; the block's gate-level netlist replays them, and
  every net's toggles are counted. Its outputs must equal the RTL's in every cycle after reset, or the script stops.
- **Run**: "Once upon a time": 4 prompt tokens in one batch, then one generated token, complete. CPU only:
  {CPU_WINDOW[1] - CPU_WINDOW[0]:,} cycles inside a matvec, times the cycles per token of [results.md](results.md).
- **Power**: OpenROAD `report_power` on those toggles.
- **Layout**: the core is placed and routed. NPU and VPU are synthesized only, so they get what layout added to
  the core: {d['tree'] * 1e3:.2f} µW of clock tree per flip-flop, {d['wire']:.2f}x the switching power.
- **Memories**: 10 pJ per cache access, {PJ_SRAM} pJ per 64-byte row of the VPU's SRAMs, DRAM 10 pJ/bit (efficient I/O) to
  20 pJ/bit, from Horowitz, "Computing's Energy Problem", ISSCC 2014.
- **Not counted**: glitches (the replay has no gate delays; multipliers have the most), the bus, bridges and MMIO,
  the caches' logic, SRAM leakage. The CPU-only chip has no NPU or VPU. CPU-only DRAM energy is on the low side:
  it reads 4 bytes at a time, and DRAM works in bursts.
"""
    (ROOT / "docs/power.md").write_text(text)
    print(text)


if __name__ == "__main__":
    if "--report" in sys.argv:
        document(json.loads((OUT / "energy.json").read_text()))
    else:
        main()
