// probe.cpp - writes each probe's record: per cycle a busy byte, the inputs,
// the outputs (bit 0 first, whole bytes). PROBE_OUT=<prefix>; the first
// PROBE_CYCLES cycles are kept, then the simulation stops.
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
