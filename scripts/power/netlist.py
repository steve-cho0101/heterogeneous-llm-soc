"""Mapped netlist (Nangate45 Verilog from ORFS) -> gatesim's input, and
gatesim's counts -> SAIF for OpenSTA.

Every combinational cell becomes one gate per output (a truth table of up to
6 inputs, from the cell's function in the liberty file), in topological order.
"""

import pathlib
import re

import numpy as np

AXI_IN, AXI_OUT = [("axi_resp", 538)], [("axi_req", 684)]
UNIT = ([("rst", 1), ("reg_req", 46), ("done_all", 128), ("axi_resp", 538)],
        [("reg_resp", 33), ("done_count", 32), ("axi_req", 684)])
# Ports in probe.sv's order, most significant first
PORTS = {
    "core_top": ([("rst", 1), ("imem_req_ready", 1), ("imem_resp", 68), ("dmem_req_ready", 1), ("dmem_resp", 36),
                  ("umem_req_ready", 1), ("umem_resp", 36), ("umem_wack", 1)],
                 [("imem_req", 73), ("dmem_req", 73), ("umem_req", 73), ("trace", 336)]),
    "npu": UNIT, "vpu": UNIT,
}


def cell_functions(lib: pathlib.Path) -> dict:
    """cell -> {output pin: (input pins, truth table)}"""
    text = lib.read_text()
    cells = {}
    for part in re.split(r"\n\s*cell \(", text)[1:]:
        name = part[:part.index(")")]
        if re.search(r"\n\s*(ff|latch|statetable)\s*\(", part):
            continue
        outs = {}
        for pin in re.split(r"\n\s*pin \(", part)[1:]:
            m = re.search(r'\bfunction\s*:\s*"([^"]*)"', pin)
            if not m:
                continue
            f = m.group(1)
            pins = sorted(set(re.findall(r"[A-Z]\w*", f)))
            if len(pins) > 6:
                continue
            e = f.replace("!", " ~ ")
            tt = 0
            for a in range(1 << len(pins)):
                env = {p: bool(a >> i & 1) for i, p in enumerate(pins)}
                py = e.replace("~", " not ").replace("&", " and ").replace("|", " or ")
                # not binds tighter than ^ here only when operands are bracketed
                py = re.sub(r"\bnot\s+(\w+)", r"(not \1)", py)
                tt |= int(bool(eval(py, {}, env))) << a
            outs[pin[:pin.index(")")]] = (pins, tt)
        cells[name] = outs
    return cells


INST = re.compile(r"^ +(\w+) (\\\S+ |\w+) \(\s*(\..*?)\);", re.S | re.M)
CONN = re.compile(r"\.(\w+)\s*\(\s*(\{.*?\}|[^(){}]*?)\s*\)", re.S)


def split_concat(s: str) -> list:
    """Bits of a connection, most significant first."""
    s = s.strip()
    if s.startswith("{"):
        s = s[1:-1]
        return [x.strip() for x in s.split(",") if x.strip()]
    return [s]


def load(block: str, path: pathlib.Path, lib: pathlib.Path):
    text = path.read_text()
    funcs = cell_functions(lib)
    ids = {"1'b0": 0, "1'b1": 1}

    def net(s):
        s = s.strip()
        if s.startswith("\\"):
            s = s[1:].strip()
        if s in ("1'h0", "1'h1"):
            s = s.replace("h", "b")
        return ids.setdefault(s, len(ids))

    def bits(ports):
        """bit 0 first"""
        r = []
        for name, w in reversed(ports):
            r += [net(name)] if w == 1 else [net(f"{name}[{i}]") for i in range(w)]
        return r

    pin_in, pin_out = (bits(p) for p in PORTS[block])
    gates, ffs, srams, insts, icgs = [], [], [], [], []
    alias = []
    for a, b in re.findall(r"^\s*assign (.*?) = (.*?);", text, re.M):
        alias.append((net(a), net(b)))
    for m in INST.finditer(text):
        cell, inst, conns = m.group(1), m.group(2).strip(), m.group(3)
        if cell in ("module", "input", "output", "wire", "assign"):
            continue
        c = {p: n for p, n in CONN.findall(conns)}
        if cell == "sram_64x512":
            row = []
            for p, w in (("we", 1), ("re", 1), ("wa", 6), ("ra", 6), ("be", 64), ("wd", 512), ("rd", 512)):
                b = expand(c[p], w)
                assert len(b) == w, (inst, p, len(b))
                row += [net(x) for x in reversed(b)]
            srams.append(row)
            continue
        c = {p: n for p, n in c.items() if n}
        pins = {p: net(n) for p, n in c.items()}
        insts.append((cell, inst, pins))
        if cell.startswith("DFF"):
            assert cell.startswith("DFF_"), cell
            ffs.append((pins["D"], pins.get("Q", -1), pins.get("QN", -1), pins["CK"]))
        elif cell.startswith("CLKGATE_"):
            icgs.append((pins["E"], pins["GCK"], pins["CK"]))
        elif cell in funcs:
            for o, (ps, tt) in funcs[cell].items():
                if o in pins:
                    gates.append(([pins[p] for p in ps], pins[o], tt))
        elif not re.match(r"(FILLCELL|TAPCELL|ANTENNA)", cell):
            raise SystemExit(f"unknown cell {cell}")
    for a, b in alias:
        gates.append(([b], a, 2))
    n = len(ids)
    spare = n                                    # a Q pin left open
    # Clock nets: the clock, the gates' outputs, and their buffers' (a laid-out clock tree)
    gate = {g[1]: i for i, g in enumerate(icgs)}
    gate[ids["clk"]] = -1
    buf = {}
    for ins, o, tt in gates:
        if len(ins) == 1 and tt == 2:
            buf.setdefault(ins[0], []).append(o)
    todo = list(gate)
    for x in todo:
        for o in buf.get(x, []):
            gate[o] = gate[x]
            todo.append(o)
    assert all(gate[g[2]] == -1 for g in icgs), "a gated clock behind another gate"
    assert not icgs or not any(gate[x] >= 0 and x in buf for x in gate), "buffers on a gated clock: not counted"
    ffs = [(d, spare if q < 0 else q, qn, gate[ck]) for d, q, qn, ck in ffs]
    n += 1

    # Topological order
    drv = np.full(n, -1)
    for g, (_, o, _t) in enumerate(gates):
        assert drv[o] < 0, "two drivers"
        drv[o] = g
    fan = [[] for _ in gates]
    need = [0] * len(gates)
    for g, (ins, _, _) in enumerate(gates):
        for i in ins:
            if drv[i] >= 0:
                fan[drv[i]].append(g)
                need[g] += 1
    order = [g for g in range(len(gates)) if need[g] == 0]
    for g in order:
        for h in fan[g]:
            need[h] -= 1
            if need[h] == 0:
                order.append(h)
    assert len(order) == len(gates), "combinational loop"
    gates = [gates[g] for g in order]
    driven = {o for _, o, _ in gates} | {f[1] for f in ffs} | {f[2] for f in ffs} | {g[1] for g in icgs} | set(pin_in)
    driven |= {b for r in srams for b in r[590:]}
    return dict(n=n, pin_in=pin_in, pin_out=pin_out, gates=gates, ffs=ffs, icgs=icgs, clocks={x for x, g in gate.items() if g < 0}, srams=srams, insts=insts, ids=ids,
                undriven=[k for k, v in ids.items() if v not in driven and v > 1])


def expand(s: str, w: int) -> list:
    """A bus connection: a concatenation, or a whole or part of a bus."""
    r = []
    for x in split_concat(s):
        m = re.match(r"^(\\?[^\s\[]+(?:\[[^\]:]*\])*)\s*\[(\d+):(\d+)\]$", x)
        k = re.match(r"^(\d+)'([bh])([0-9a-f]+)$", x)
        if m:
            hi, lo = int(m.group(2)), int(m.group(3))
            r += [f"{m.group(1)}[{i}]" for i in range(hi, lo - 1, -1)]
        elif k:
            v = int(k.group(3), 2 if k.group(2) == "b" else 16)
            r += [f"1'b{v >> i & 1}" for i in range(int(k.group(1)) - 1, -1, -1)]
        else:
            r.append(x)
    if len(r) == 1 and w > 1:
        r = [f"{r[0].strip()}[{i}]" for i in range(w - 1, -1, -1)]
    return r


def write_bin(nl: dict, path: pathlib.Path) -> None:
    gi = np.zeros((len(nl["gates"]), 6), "<i4")
    for g, (ins, _, _) in enumerate(nl["gates"]):
        gi[g, :len(ins)] = ins
    tt = np.array([t for *_, t in nl["gates"]], np.uint64)
    parts = [[nl["n"]], nl["pin_in"], nl["pin_out"], gi.reshape(-1), [o for _, o, _ in nl["gates"]],
             (tt & 0xFFFFFFFF).astype("<u4").view("<i4"), (tt >> np.uint64(32)).astype("<u4").view("<i4"),
             *([f[k] for f in nl["ffs"]] for k in range(4)),
             *([g[k] for g in nl["icgs"]] for k in range(2)), [x for r in nl["srams"] for x in r]]
    with open(path, "wb") as f:
        for p in parts:
            a = np.asarray(p, "<i4")
            f.write(np.array([a.size], "<i4").tobytes() + a.tobytes())


def read_counts(path: pathlib.Path):
    """{0: (cycles, toggles, share of time high), 1: ...}: unit idle, busy"""
    raw = path.read_bytes()
    n, *cyc = np.frombuffer(raw, "<i8", 3)
    a = np.frombuffer(raw, "<u4", offset=24).reshape(4, n)
    r = {}
    for b in (0, 1):
        tc, hi = a[2 * b], a[2 * b + 1]
        r[b] = (int(cyc[b]), tc, hi / max(cyc[b] / 16, 1))
    return r


def write_saif(nl: dict, cycles: int, tc, high, period_ps: int, path: pathlib.Path) -> None:
    """Every pin of every cell, except the ungated clock (create_clock gives it)."""
    high = high.copy()
    for _, ck, _ in nl["icgs"]:
        high[ck] = tc[ck] / 4 / cycles          # 2 toggles per pulse, high half of a cycle
    dur = cycles * period_ps
    hi = np.minimum((np.clip(high, 0, 1) * dur).astype(np.int64), dur)
    rec = [f"(T0 {dur - h}) (T1 {h}) (TX 0) (TC {t})" for h, t in zip(hi.tolist(), tc.tolist())]
    with open(path, "w") as f:
        f.write(f'(SAIFILE\n(SAIFVERSION "2.0")\n(DIRECTION "backward")\n(DIVIDER / )\n(TIMESCALE 1 ps)\n'
                f"(DURATION {dur})\n(INSTANCE dut\n")
        for cell, inst, pins in nl["insts"]:
            p = " ".join(f"({k} {rec[n]})" for k, n in pins.items() if n not in nl["clocks"])
            if p:
                name = inst.lstrip("\\")
                f.write(f"(INSTANCE {name} (NET {p}))\n")
        f.write("))\n")
