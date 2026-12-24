// probe.cpp - writes each probe's record: per cycle a busy byte, the inputs,
// the outputs (bit 0 first, whole bytes). PROBE_OUT=<prefix>; the first
// PROBE_CYCLES cycles are kept, then the simulation stops. PROBE_SKIP=1 (the
// units' own tests) leaves out quiet cycles: the unit idle, no register access
// and no DONE change for 16 cycles, so its state stands still.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
#include "svdpi.h"

extern "C" void port_dump(int id, int busy, int ni, int no, const svBitVecVal *i, const svBitVecVal *o) {
    static FILE *f[3];
    static long n[3];
    static const char *out = getenv("PROBE_OUT");
    static const long max = atol(getenv("PROBE_CYCLES") ? getenv("PROBE_CYCLES") : "0");
    if (!f[id]) {
        f[id] = fopen((std::string(out) + ".p" + char('0' + id)).c_str(), "wb");
        if (!f[id]) { perror("probe"); exit(1); }
        setvbuf(f[id], nullptr, _IOFBF, 1 << 20);
    }
    static const bool skip = getenv("PROBE_SKIP") != nullptr;
    static int quiet[3];
    static uint32_t done[3][5];
    if (skip) {
        if (id == 0) return;
        // i: rst 712, reg_req 711:666 (valid first), done_all 665:538, axi_resp 537:0
        bool same = true;
        for (int w = 0; w < 5; w++) {
            uint32_t v = i[16 + w];
            if (w == 0) v &= ~0u << 26;                 // from bit 538
            if (w == 4) v &= (1u << 26) - 1;            // up to bit 665
            same &= v == done[id][w];
            done[id][w] = v;
        }
        bool active = busy || (i[22] >> 7 & 1) || (i[22] >> 8 & 1) || !same;
        quiet[id] = active ? 0 : quiet[id] + 1;
        if (quiet[id] > 16) return;
    }
    if (n[id] == max) {
        for (FILE *g : f) if (g) fflush(g);
        fflush(stdout);
        if (id == 2) _exit(0);
        return;
    }
    n[id]++;
    fputc(busy, f[id]);
    fwrite(i, 1, (ni + 7) / 8, f[id]);
    fwrite(o, 1, (no + 7) / 8, f[id]);
}
