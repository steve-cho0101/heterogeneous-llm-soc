// soc_host.c - load a program and a model image into the SoC on the FPGA, run
// it, and print what it prints. The same source runs against the simulated FPGA.
//
//   soc_host [options] program.hex [image]
//     -s <slot>   FPGA slot (0)
//     -2          half clock
//     -c <file>   the program's output goes here (default: stdout)
//     -v          read everything back and compare
//     -m          test the memory first (1 MiB)
//     -z <bytes>  clear this much after the image (default: a model's scratch area)
//     -k <us>     stop the SoC after this long, load again and start over (a test)
//     -t <s>      give up after this many seconds without a sign of life (10)
//
// A mark (sw/llm/model.c) prints "MARK <value> <cycle>". Mark -2 asks for the
// next chat message: a line "<n_prompt> <steps> <at> <tokens at..n_prompt-1>"
// on stdin, as in tb/soc_tb.sv (+CHAT). Exit code: 0 if the program's was 0.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "f2.h"
#include "llm.h"

#define RAM_BYTES   0x10000u
#define IMAGE_BASE  0x40000000ull
#define SHARED_SIZE 0x40000000ull
#define REF_MHZ     250.0
#define WORD(f)     (IMAGE_BASE + offsetof(llm_header_t, f))

static void die(const char *msg, const char *what) {
    fprintf(stderr, "soc_host: %s%s%s\n", msg, what ? " " : "", what ? what : "");
    exit(1);
}

static uint8_t *load_hex(const char *file) {            // one 32-bit word per line
    FILE *f = fopen(file, "r");
    if (!f) die("cannot open", file);
    uint32_t *ram = calloc(1, RAM_BYTES), w;
    size_t n = 0;
    while (fscanf(f, "%x", &w) == 1) {
        if (n == RAM_BYTES / 4) die("program over 64 KiB:", file);
        ram[n++] = w;
    }
    fclose(f);
    if (!n) die("no program in", file);
    return (uint8_t *)ram;
}

static uint8_t *load_file(const char *file, size_t *size) {   // padded with zeros to a multiple of 64
    FILE *f = fopen(file, "rb");
    if (!f) die("cannot open", file);
    fseek(f, 0, SEEK_END);
    size_t n = (size_t)ftell(f);
    rewind(f);
    *size = (n + 63) & ~(size_t)63;
    if (*size > SHARED_SIZE) die("image over 1 GiB:", file);
    uint8_t *p = calloc(1, *size + 64);
    if (fread(p, 1, n, f) != n) die("cannot read", file);
    fclose(f);
    return p;
}

// Zeros, written by the FPGA in whole 64-byte lines: memory has ECC, and a line
// must have been written whole before anything writes a part of it (the host's
// writes are 8 bytes)
static void clear(uint64_t addr, uint64_t n) {
    f2_set(R_CLR_LINE, (uint32_t)(addr / 64));
    f2_set(R_CLR_N, (uint32_t)((n + 63) / 64));
    for (int i = 0; f2_get(R_STATUS) & ST_CLEAR; i++) {
        if (i > 1000000) die("clearing memory does not finish", NULL);
        f2_wait_us(1);
    }
}

static void verify(uint64_t addr, const uint8_t *want, size_t n) {
    uint8_t got[4096];
    for (size_t i = 0, k; i < n; i += k) {
        k = n - i < sizeof got ? n - i : sizeof got;
        f2_read(addr + i, got, k);
        for (size_t j = 0; j < k; j++)
            if (got[j] != want[i + j]) {
                fprintf(stderr, "soc_host: memory at %llx is %02x, not %02x\n",
                        (unsigned long long)(addr + i + j), got[j], want[i + j]);
                exit(1);
            }
    }
}

static void memory_test(void) {                         // random data, then words over it
    size_t n = 1 << 20;
    uint8_t *p = malloc(n);
    uint64_t addr = IMAGE_BASE + SHARED_SIZE - n;
    for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(rand() >> 7);
    clear(addr, n);
    uint8_t *zeros = calloc(1, 8192);
    verify(addr, zeros, 8192);
    verify(addr + n - 8192, zeros, 8192);
    free(zeros);
    f2_write(addr, p, n);
    for (int i = 0; i < 64; i++) {
        size_t at = (size_t)rand() % (n / 4 - 8) * 4, k = (size_t)(1 + rand() % 8) * 4;
        for (size_t j = 0; j < k; j++) p[at + j] ^= 0x5A;
        f2_write(addr + at, p + at, k);
    }
    verify(addr, p, n);
    free(p);
    fprintf(stderr, "memory test: ok\n");
}

static double clock_mhz(void) {                         // the SoC's clock against the shell's 250 MHz
    uint32_t s0 = f2_get(R_TICK_SOC), r0 = f2_get(R_TICK_REF), s, r;
    do {
        f2_wait_us(100);
        s = f2_get(R_TICK_SOC);
        r = f2_get(R_TICK_REF);
    } while (r - r0 < 400);                             // 1.6 ms: within 0.5%
    return REF_MHZ * (s - s0) / (r - r0);
}

static void stop(void) {                                // SoC in reset, its memory traffic finished
    f2_set(R_CTRL, f2_get(R_CTRL) & ~CTRL_RUN);
    f2_wait_us(10);
    for (int i = 0; f2_get(R_STATUS) & ST_BUSY; i++) {
        if (i > 1000) die("the SoC's memory requests do not finish", NULL);
        f2_wait_us(10);
    }
}

static void next_turn(void) {                           // a chat message from stdin; end of file: n_prompt 0
    static uint32_t turns, prompt;
    uint32_t n = 0, steps = 0, at = 0;
    if (!turns) f2_read(WORD(prompt), &prompt, 4);
    fflush(stdout);
    if (scanf("%u %u %u", &n, &steps, &at) != 3) n = steps = at = 0;
    for (uint32_t i = at; i < n; i++) {
        uint32_t t;
        if (scanf("%u", &t) != 1) die("chat: tokens missing", NULL);
        f2_write(IMAGE_BASE + prompt + 4 * i, &t, 4);
    }
    turns++;
    f2_write(WORD(n_prompt), &n, 4);
    f2_write(WORD(steps), &steps, 4);
    f2_write(WORD(turn), &turns, 4);                    // last: the program waits for it
}

int main(int argc, char **argv) {
    int slot = 0, half = 0, check = 0, memtest = 0, opt;
    long long clear_bytes = -1;
    double limit = 10;
    unsigned early = 0;
    FILE *out = stdout;
    while ((opt = getopt(argc, argv, "s:2c:vmz:k:t:")) != -1) switch (opt) {
        case 's': slot = atoi(optarg); break;
        case '2': half = 1; break;
        case 'c': if (!(out = fopen(optarg, "w"))) die("cannot open", optarg); break;
        case 'v': check = 1; break;
        case 'm': memtest = 1; break;
        case 'z': clear_bytes = atoll(optarg); break;
        case 'k': early = (unsigned)atoi(optarg); break;
        case 't': limit = atof(optarg); break;
        default:  die("see the top of fpga/host/soc_host.c for the options", NULL);
    }
    if (optind >= argc) die("which program?", NULL);
    uint8_t *ram = load_hex(argv[optind]), *image = NULL;
    size_t size = 0;
    if (optind + 1 < argc) image = load_file(argv[optind + 1], &size);

    // The part of memory the program uses: the image, then a model's scratch area
    uint64_t end = size;
    if (size) {
        const llm_header_t *h = (const llm_header_t *)image;
        if (clear_bytes >= 0) end = size + (uint64_t)clear_bytes;
        else if (h->magic == LLM_MAGIC && (uint64_t)h->scratch + h->scratch_bytes > end)
            end = (uint64_t)h->scratch + h->scratch_bytes;
        end = (end + 63) & ~63ull;
        if (end > SHARED_SIZE) die("the program needs over 1 GiB", NULL);
    }

    f2_open(slot);
    if (f2_get(R_ID) != F2_ID) die("this FPGA does not hold the SoC", NULL);
    stop();
    f2_set(R_CTRL, half ? CTRL_HALF : 0);
    for (int i = 0; (f2_get(R_STATUS) & (ST_DDR | ST_LOCKED)) != (ST_DDR | ST_LOCKED); i++) {
        if (i > 10000) die("DDR or clock not ready", NULL);
        f2_wait_us(100);
    }
    double mhz = clock_mhz();
    fprintf(stderr, "SoC clock: %.1f MHz\n", mhz);
    if (memtest) memory_test();

    for (;; early = 0) {
        clear(0, RAM_BYTES);
        f2_write(0, ram, RAM_BYTES);
        if (size) {
            clear(IMAGE_BASE, end);                     // the image and the program's working area
            f2_write(IMAGE_BASE, image, size);
        }
        if (check) {
            verify(0, ram, RAM_BYTES);
            if (size) verify(IMAGE_BASE, image, size);
            fprintf(stderr, "memory contents: ok\n");
        }
        f2_set(R_CTRL, (half ? CTRL_HALF : 0) | CTRL_RUN);
        if (!early) break;
        f2_wait_us(early);
        fprintf(stderr, "stopped early (%s), starting over\n", f2_get(R_STATUS) & ST_BUSY ? "busy" : "idle");
        stop();
    }
    uint32_t seen = f2_get(R_TICK_REF);                 // last sign of life, in 250 MHz cycles / 1024
    int halted = 0;
    for (;;) {
        uint32_t info = f2_get(R_EV_INFO);
        if (info & EV_VALID) {
            uint32_t value = f2_get(R_EV_VALUE);
            uint64_t cycle = (uint64_t)(info & 0xFFFF) << 32 | f2_get(R_EV_CYCLE);
            f2_set(R_EV_POP, 0);
            if (info & EV_MARK) {
                printf("MARK %d %llu\n", (int)value, (unsigned long long)cycle);
                fflush(stdout);
                if (value == LLM_NEXT_TURN && image) next_turn();
            } else {
                fputc((int)value, out);
            }
            seen = f2_get(R_TICK_REF);
            continue;
        }
        if (halted) break;                              // halted, and no event since
        halted = (f2_get(R_STATUS) & ST_HALT) != 0;
        if (!halted && (f2_get(R_TICK_REF) - seen) * 1024.0 / (REF_MHZ * 1e6) > limit) {
            fprintf(stderr, "soc_host: nothing for %g s, stopping (SoC reads with errors: %u)\n", limit, f2_get(R_RD_ERR));
            f2_set(R_CTRL, half ? CTRL_HALF : 0);
            return 2;
        }
    }
    uint32_t code = f2_get(R_EXIT), errs = f2_get(R_RD_ERR);
    int lost = (f2_get(R_STATUS) & ST_LOST) != 0;
    if (errs) fprintf(stderr, "SoC reads with errors: %u (on a wrong path they do no harm)\n", errs);
    if (lost) fprintf(stderr, "soc_host: output lost, the event FIFO was full\n");
    stop();
    f2_close();
    if (out != stdout) fclose(out);
    printf("%s\n", code || lost ? "FAIL" : "PASS");
    return code || lost;
}
