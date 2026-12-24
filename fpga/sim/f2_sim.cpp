// f2_sim.cpp - f2.h on the simulated FPGA: the shell's side of PCIS (random
// bursts, gaps and stalls, several in flight) and OCL. As the real shell, it
// allows a transaction 8 us. Simulator arguments (+WAVE, +DDR_LATENCY=...)
// come from $F2_SIM.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <sstream>
#include <string>
#include <vector>

#include "Vf2_tb.h"
#include "verilated.h"
#include "f2.h"

static VerilatedContext *ctx;
static Vf2_tb *top;
static uint64_t cycles;
static constexpr uint64_t TIMEOUT = 2000;          // 8 us at 250 MHz
static constexpr uint64_t PCIE = 100;              // a register access: 0.4 us

[[noreturn]] static void fail(const char *msg) {
    fprintf(stderr, "f2_sim: %s at %.3f us\n", msg, cycles * 0.004);
    exit(3);
}

static bool chance(int percent) { return rand() % 100 < percent; }

// To just after the next rising edge; inputs are then set for the one after
static void tick() {
    top->eval();
    for (bool was = top->clk;;) {
        if (ctx->gotFinish() || !top->eventsPending()) fail("the simulation ended");
        ctx->time(top->nextTimeSlot());
        top->eval();
        if (!was && top->clk) break;
        was = top->clk;
    }
    cycles++;
}

extern "C" void f2_open(int) {
    ctx = new VerilatedContext;
    std::vector<std::string> args{"f2_sim"};
    if (const char *s = getenv("F2_SIM")) {
        std::istringstream in(s);
        for (std::string a; in >> a;) args.push_back(a);
    }
    std::vector<const char *> argv;
    for (auto &a : args) argv.push_back(a.c_str());
    ctx->commandArgs((int)argv.size(), argv.data());
#if VM_TRACE
    ctx->traceEverOn(true);
#endif
    top = new Vf2_tb{ctx};
    for (int i = 0; i < 20; i++) tick();
    top->rst_n = 1;
    for (int i = 0; i < 20; i++) tick();
}

extern "C" void f2_close(void) {
    top->final();
    delete top;
    delete ctx;
}

extern "C" void f2_wait_us(unsigned us) {
    for (uint64_t n = us * 250ull; n; n--) tick();
}

extern "C" uint32_t f2_get(uint32_t reg) {
    for (uint64_t i = 0; i < PCIE; i++) tick();
    top->o_araddr = reg;
    top->o_arvalid = 1;
    uint64_t start = cycles;
    for (;;) {
        top->eval();
        bool taken = top->o_arready;
        tick();
        if (taken) break;
        if (cycles - start > TIMEOUT) fail("register read not accepted");
    }
    top->o_arvalid = 0;
    top->o_rready = 1;
    while (!top->o_rvalid) {
        tick();
        if (cycles - start > TIMEOUT) fail("register read not answered");
    }
    uint32_t v = top->o_rdata;
    tick();
    top->o_rready = 0;
    return v;
}

extern "C" void f2_set(uint32_t reg, uint32_t value) {
    top->o_awaddr = reg;
    top->o_wdata = value;
    bool aw = true, w = true;
    top->o_bready = 1;
    uint64_t start = cycles;
    int late = rand() % 3;                          // the data may come after the address
    while (aw || w || !top->o_bvalid) {
        top->o_awvalid = aw;
        top->o_wvalid = w && late-- <= 0;
        top->eval();
        bool a = top->o_awvalid && top->o_awready, d = top->o_wvalid && top->o_wready;
        tick();
        if (a) aw = false;
        if (d) w = false;
        top->o_awvalid = aw;
        top->o_wvalid = 0;
        if (cycles - start > TIMEOUT) fail("register write not answered");
    }
    top->o_awvalid = 0;
    tick();
    top->o_bready = 0;
}

struct Burst { uint64_t addr; size_t at, n; uint64_t start; };

// Cut a transfer as PCIe would: up to 512 bytes, not over a 4 KiB boundary
static std::deque<Burst> cut(uint64_t addr, size_t n) {
    std::deque<Burst> q;
    for (size_t at = 0; at < n;) {
        size_t k = chance(20) ? 4u * (1 + rand() % 16) : 64u << (rand() % 4);
        k = std::min({k, n - at, (size_t)(4096 - (addr + at) % 4096)});
        q.push_back({addr + at, at, k, 0});
        at += k;
    }
    return q;
}

static int beats(const Burst &b) { return (int)((b.addr % 64 + b.n + 63) / 64); }

extern "C" void f2_write(uint64_t addr, const void *data, size_t n) {
    const uint8_t *p = (const uint8_t *)data;
    std::deque<Burst> aq = cut(addr, n), wq = aq, bq;
    int beat = 0;
    size_t issued = 0, sent = 0, answered = 0;
    top->bready = 0;
    while (!aq.empty() || !wq.empty() || !bq.empty()) {
        if (!aq.empty() && !top->awvalid && bq.size() < 16) {
            top->awaddr = aq.front().addr;
            top->awlen = beats(aq.front()) - 1;
            top->awid = 0x20 + issued % 4;
            top->awvalid = 1;
            aq.front().start = cycles;
            bq.push_back(aq.front());
        }
        if (!wq.empty() && !top->wvalid && !chance(10) && sent < issued + top->awvalid) {
            Burst &b = wq.front();
            uint8_t line[64] = {0};
            uint64_t strb = 0, base = (b.addr & ~63ull) + 64ull * beat;
            for (int i = 0; i < 64; i++)
                if (base + i >= b.addr && base + i < b.addr + b.n) {
                    line[i] = p[b.at + (base + i - b.addr)];
                    strb |= 1ull << i;
                }
            memcpy(top->wdata.data(), line, 64);
            top->wstrb = strb;
            top->wlast = beat == beats(b) - 1;
            top->wvalid = 1;
        }
        top->bready = !chance(10);
        top->eval();
        bool a = top->awvalid && top->awready, w = top->wvalid && top->wready, last = top->wlast;
        bool b = top->bvalid && top->bready;
        if (b) {
            if (bq.empty()) fail("a write answer too many");
            if (top->bresp) fail("write error");
            if (top->bid != 0x20 + answered++ % 4) fail("write answer with a wrong id");
            bq.pop_front();
        }
        if (!bq.empty() && cycles - bq.front().start > TIMEOUT) fail("PCIS write timeout (8 us)");
        tick();
        if (a) { top->awvalid = 0; aq.pop_front(); issued++; }
        if (w) {
            top->wvalid = 0;
            beat++;
            if (last) { wq.pop_front(); beat = 0; sent++; }
        }
    }
    top->bready = 0;
}

extern "C" void f2_read(uint64_t addr, void *data, size_t n) {
    uint8_t *p = (uint8_t *)data;
    std::deque<Burst> aq = cut(addr, n), rq;
    int beat = 0;
    size_t issued = 0, done = 0;
    while (!aq.empty() || !rq.empty()) {
        if (!aq.empty() && !top->arvalid && rq.size() < 16) {
            top->araddr = aq.front().addr;
            top->arlen = beats(aq.front()) - 1;
            top->arid = 0x20 + issued % 4;
            top->arvalid = 1;
            aq.front().start = cycles;
            rq.push_back(aq.front());
        }
        top->rready = !chance(10);
        top->eval();
        bool a = top->arvalid && top->arready;
        if (top->rvalid && top->rready) {
            if (rq.empty()) fail("a read answer too many");
            Burst &b = rq.front();
            if (top->rid != 0x20 + done % 4) fail("read answer with a wrong id");
            if (top->rresp) fail("read error (ECC: never written?)");
            if (top->rlast != (beat == beats(b) - 1)) fail("wrong rlast");
            uint8_t line[64];
            memcpy(line, top->rdata.data(), 64);
            uint64_t base = (b.addr & ~63ull) + 64ull * beat;
            for (int i = 0; i < 64; i++)
                if (base + i >= b.addr && base + i < b.addr + b.n) p[b.at + (base + i - b.addr)] = line[i];
            beat++;
            if (top->rlast) { rq.pop_front(); beat = 0; done++; }
        }
        if (!rq.empty() && cycles - rq.front().start > TIMEOUT) fail("PCIS read timeout (8 us)");
        tick();
        if (a) { top->arvalid = 0; aq.pop_front(); issued++; }
    }
    top->rready = 0;
}
