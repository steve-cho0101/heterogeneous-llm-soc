// gatesim.cpp - replays a block's recorded inputs through its gate-level
// netlist, checks its outputs against the RTL's every cycle, and counts the
// toggles of every net.
//
//   gatesim <netlist.bin> <record> <from> <to> <counts.out>
//
// Clock gates (CLKGATE cells): a gated flip-flop takes its input only if the
// gate's enable was high in the cycle before the edge.
//
// Zero delay: a net changes at most once per cycle, so glitches are not
// counted. Event driven: only gates whose inputs changed are evaluated.
// netlist.bin is written by run.py (gates in topological order).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
using std::vector;

static FILE *nf;
static vector<int32_t> rd() {
    int32_t n;
    if (fread(&n, 4, 1, nf) != 1) exit(2);
    vector<int32_t> v(n);
    if (n && fread(v.data(), 4, n, nf) != size_t(n)) exit(2);
    return v;
}

int main(int argc, char **argv) {
    if (argc != 6) return 2;
    nf = fopen(argv[1], "rb");
    int nets = rd()[0];
    auto in = rd(), out = rd();                 // port bits' nets, bit 0 first
    auto gi = rd(), go = rd(), tl = rd(), th = rd();   // gates: 6 inputs, output, truth table
    auto d = rd(), q = rd(), qn = rd();         // flip-flops (qn: -1 if unused)
    auto fg = rd();                             // ... their clock gate (-1: none)
    auto ge = rd(), gck = rd();                 // clock gates: enable, gated clock
    auto sram = rd();                           // per SRAM: we re wa[6] ra[6] be[64] wd[512] rd[512]
    fclose(nf);
    const int S = 1102;
    int ng = go.size(), nd = d.size(), ns = sram.size() / S;
    vector<uint8_t> v(nets, 0);
    vector<int> fs(nets + 1), fo(gi.size());    // fanout lists
    for (int x : gi) fs[x + 1]++;
    for (int i = 0; i < nets; i++) fs[i + 1] += fs[i];
    { auto p = fs; for (size_t k = 0; k < gi.size(); k++) fo[p[gi[k]]++] = k / 6; }
    vector<uint64_t> dirty((ng + 63) / 64, ~0ull);
    if (ng % 64) dirty.back() = (1ull << (ng % 64)) - 1;
    vector<uint32_t> tc[2], t1[2];              // toggles, cycles high: [idle, busy]
    for (int b : {0, 1}) { tc[b].assign(nets, 0); t1[b].assign(nets, 0); }
    vector<uint32_t> since(nets, 0);
    bool on = false;
    int bk = 0;
    long cyc = 0, count[2] = {0, 0};
    auto set = [&](int n, uint8_t x) {
        if (v[n] == x) return;
        v[n] = x;
        if (on) tc[bk][n]++;
        for (int k = fs[n]; k < fs[n + 1]; k++) dirty[fo[k] >> 6] |= 1ull << (fo[k] & 63);
    };
    vector<vector<uint8_t>> mem(ns, vector<uint8_t>(64 * 512, 0));
    vector<long> srd(2, 0), swr(2, 0);
    int ib = (in.size() + 7) / 8, ob = (out.size() + 7) / 8;
    vector<uint8_t> rec(1 + ib + ob), nq(nd), en(ge.size());
    struct Rd { int k; uint8_t row[512]; };
    vector<Rd> rds;
    FILE *f = fopen(argv[2], "rb");
    if (!f) return 2;
    long from = atol(argv[3]), to = atol(argv[4]), bad = 0, first = -1;
    vector<long> badbit(out.size(), 0);
    if (nets > 1) set(1, 1);                    // net 0: constant 0, net 1: constant 1
    while (cyc < to && fread(rec.data(), 1, rec.size(), f) == rec.size()) {
        on = cyc >= from;
        bk = rec[0] & 1;
        for (size_t i = 0; i < in.size(); i++) set(in[i], rec[1 + i / 8] >> (i % 8) & 1);
        for (size_t w = 0; w < dirty.size(); w++)
            while (dirty[w]) {
                int g = w * 64 + __builtin_ctzll(dirty[w]);
                dirty[w] &= dirty[w] - 1;
                const int32_t *p = &gi[6 * g];
                int a = v[p[0]] | v[p[1]] << 1 | v[p[2]] << 2 | v[p[3]] << 3 | v[p[4]] << 4 | v[p[5]] << 5;
                set(go[g], (a < 32 ? uint32_t(tl[g]) >> a : uint32_t(th[g]) >> (a - 32)) & 1);
            }
        bool miss = false;
        for (size_t i = 0; i < out.size(); i++)
            if (v[out[i]] != (rec[1 + ib + i / 8] >> (i % 8) & 1)) { badbit[i]++; miss = true; }
        if (miss) { bad++; if (first < 0) first = cyc; }
        if (on) {
            count[bk]++;
            if (cyc % 16 == 0) for (int n = 0; n < nets; n++) t1[bk][n] += v[n];   // sampled
        }
        // The clock edge
        for (size_t g = 0; g < ge.size(); g++) {
            en[g] = v[ge[g]];
            if (on && en[g]) tc[bk][gck[g]] += 2;       // the gated clock's pulse
        }
        for (int i = 0; i < nd; i++) nq[i] = v[d[i]];
        rds.clear();
        for (int k = 0; k < ns; k++) {
            const int32_t *p = &sram[S * k];
            int wa = 0, ra = 0;
            for (int b = 0; b < 6; b++) { wa |= v[p[2 + b]] << b; ra |= v[p[8 + b]] << b; }
            if (v[p[1]]) {
                rds.push_back({k, {}});
                memcpy(rds.back().row, &mem[k][512 * ra], 512);
                if (on) srd[bk]++;
            }
            if (v[p[0]]) {
                for (int b = 0; b < 512; b++) if (v[p[14 + b / 8]]) mem[k][512 * wa + b] = v[p[78 + b]];
                if (on) swr[bk]++;
            }
        }
        for (int i = 0; i < nd; i++) {
            if (fg[i] >= 0 && !en[fg[i]]) continue;
            set(q[i], nq[i]); 
            if (qn[i] >= 0) set(qn[i], !nq[i]);
        }
        for (auto &r : rds) for (int b = 0; b < 512; b++) set(sram[S * r.k + 590 + b], r.row[b]);
        cyc++;
    }
    printf("cycles %ld window idle %ld busy %ld sram_rd %ld %ld sram_wr %ld %ld mismatch_cycles %ld first %ld\n",
           cyc, count[0], count[1], srd[0], srd[1], swr[0], swr[1], bad, first);
    int shown = 0;
    for (size_t i = 0; i < out.size() && shown < 12; i++) if (badbit[i]) { printf("  output bit %zu: %ld\n", i, badbit[i]); shown++; }
    FILE *o = fopen(argv[5], "wb");
    int64_t h[3] = {nets, count[0], count[1]};
    fwrite(h, 8, 3, o);
    for (int b : {0, 1}) { fwrite(tc[b].data(), 4, nets, o); fwrite(t1[b].data(), 4, nets, o); }
    fclose(o);
    return 0;
}
