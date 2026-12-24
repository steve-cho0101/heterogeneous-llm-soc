#!/usr/bin/env python3
"""Check a DRAM command log (+DRAM_LOG=) against the timing rules.

    python3 scripts/dram_check.py <ddr4 | ddr4x32 | ddr4x16 | ddr5> <log>

Written apart from tb/dram.sv: it only sees the commands, sorts them by time
and checks every pair a rule covers. Times are in ps. Log lines: P time bank;
A time bank row; R/W time bank row data-start data-end; F time (refresh).
"""

import collections
import sys

DDR4 = dict(burst=3332, ccd_l=5000, rcd=14160, cl=14160, cwl=10000, rp=14160, ras=32000, rrd_s=3332, rrd_l=4900,
            faw=21000, rtp=7500, wr=15000, wtr_s=2500, wtr_l=7500, rtw=1666, rfc=350000, refi=7800000, groups=4, bursts=1)
KINDS = {
    "ddr4": DDR4, "ddr4x32": DDR4 | dict(bursts=2), "ddr4x16": DDR4 | dict(bursts=4),
    "ddr5": dict(burst=3632, ccd_l=5000, rcd=14545, cl=14545, cwl=13637, rp=14545, ras=32000, rrd_s=3632, rrd_l=5000,
                 faw=14545, rtp=7500, wr=30000, wtr_s=2500, wtr_l=10000, rtw=2497, rfc=295000, refi=3900000, groups=8, bursts=1),
}


def main() -> None:
    if len(sys.argv) != 3 or sys.argv[1] not in KINDS:
        sys.exit(__doc__)
    k = KINDS[sys.argv[1]]
    G, length = k["groups"], k["burst"] * k["bursts"]
    tail = length - k["burst"]                     # from the first column command to the last
    order = {"P": 0, "F": 1, "A": 2, "R": 3, "W": 3}
    cmds = [(int(f[1]), order[f[0]], f[0], *map(int, f[2:])) for f in map(str.split, open(sys.argv[2]))]
    cmds.sort()
    bad = collections.Counter()
    first = {}

    def need(ok, rule, c):
        if not ok:
            bad[rule] += 1
            first.setdefault(rule, c)

    never = -10**12
    row, act, pre = [None] * 4 * G, [never] * 4 * G, [never] * 4 * G
    rd, wr_end = [never] * 4 * G, [never] * 4 * G  # last column read; end of the last write data
    acts = []                                      # (time, group)
    cas = [never] * G                              # last column command per group
    last_cas, wend, wend_g = never, never, [never] * G
    ref, bus_end, bus_wr = never, 0, False
    n = collections.Counter()
    for c in cmds:
        t, _, op = c[:3]
        n[op] += 1
        if op == "F":
            need(all(r is None for r in row), "refresh with a row open", c)
            need(t - max(pre) >= k["rp"], "tRP before refresh", c)
            need(t - ref >= k["rfc"], "tRFC", c)
            if ref != never:
                need(t - ref <= 2 * k["refi"], "tREFI", c)
            ref = t
            continue
        b = c[3]
        g = b % G
        need(t - ref >= k["rfc"], "tRFC", c)
        if op == "P":
            need(row[b] is not None, "precharge of a closed bank", c)
            need(t - act[b] >= k["ras"], "tRAS", c)
            need(t - rd[b] >= k["rtp"], "tRTP", c)
            need(t - wr_end[b] >= k["wr"], "tWR", c)
            row[b], pre[b] = None, t
        elif op == "A":
            need(row[b] is None, "activate of an open bank", c)
            need(t - pre[b] >= k["rp"], "tRP", c)
            need(t - act[b] >= k["ras"] + k["rp"], "tRC", c)
            for u, h in acts[-4:]:
                need(t - u >= (k["rrd_l"] if h == g else k["rrd_s"]), "tRRD", c)
            if len(acts) >= 4:
                need(t - acts[-4][0] >= k["faw"], "tFAW", c)
            acts.append((t, g))
            row[b], act[b] = c[4], t
        else:
            start, end = c[5], c[6]
            need(row[b] == c[4], "column command to a row that is not open", c)
            need(t - act[b] >= k["rcd"], "tRCD", c)
            need(t - cas[g] >= k["ccd_l"], "tCCD_L", c)
            need(t - last_cas >= k["burst"], "tCCD_S", c)
            need(start - t == (k["cl"] if op == "R" else k["cwl"]), "CL / CWL", c)
            need(end - start == length, "burst length", c)
            need(start >= bus_end, "data bus overlap", c)
            if op == "R":
                need(t - wend >= k["wtr_s"] and t - wend_g[g] >= k["wtr_l"], "tWTR", c)
                rd[b] = t + tail
            else:
                need(bus_wr or start - bus_end >= k["rtw"], "tRTW", c)
                wr_end[b] = wend = wend_g[g] = end
            cas[g] = last_cas = t + tail
            bus_end, bus_wr = end, op == "W"
    if cmds and cmds[-1][0] > 2 * k["refi"]:
        need(abs(n["F"] - cmds[-1][0] / k["refi"]) <= 2, "number of refreshes", cmds[-1])
    print(f"{sys.argv[1]}: {len(cmds)} commands ({', '.join(f'{v} {x}' for x, v in sorted(n.items()))}): "
          + ("every rule holds" if not bad else "VIOLATIONS " + ", ".join(f"{r} x{v} (first {first[r]})" for r, v in bad.items())))
    sys.exit(1 if bad or not cmds else 0)


if __name__ == "__main__":
    main()
