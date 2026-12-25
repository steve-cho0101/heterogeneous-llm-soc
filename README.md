# Heterogeneous LLM SoC

A RISC-V SoC that runs a language model: a 2-wide out-of-order core
([core/](core), from
[2-Wide-Superscalar-Out-of-Order-RISC-V-Core](https://github.com/steve-cho0101/2-Wide-Superscalar-Out-of-Order-RISC-V-Core),
with an uncached port and a real FENCE added for this) controls an NPU for matrix-vector products and a VPU for
element-wise math, all in int8 and fixed point. It runs llama2.c's
stories15M (6 layers, dim 288, vocab 32000) in cycle-accurate simulation
(Verilator), bit-exact against a Python reference of the same fixed-point
model.

**About 425 tokens per second, 182x faster than the core alone, with an estimated 89x less
on-chip energy.** That is 308K cycles per generated token with DDR4-2400 timing, at the core's
131 MHz in 45 nm (OpenROAD). The NPU streams weights for 92% of that time.

`make demo`: type a prompt, and the simulated RTL writes the story as you watch
(1 to 2 tokens per second on a laptop; its memory is the simpler fixed latency below).

```
> Once upon a time
Once upon a time, there was a little girl named Lily. She loved to play outside in

Tokens match the Python reference.
  prompt         5 tokens, first new token after 4.3 ms at 131 MHz
  generated      16 tokens, 314.8K cycles each: 416 tokens/s at 131 MHz
```

## Design

![Block diagram of the SoC](docs/soc-diagram.svg)

The core sends commands as stores to MMIO; each unit has a command queue
and a DONE counter. A command can wait for another unit's DONE count, so the
NPU and VPU chain a whole token on their own; the CPU waits only for the
next token (argmax on the VPU).

| Block | What |
|---|---|
| Core | RV32IM, 2-wide out of order; 4 KiB I- and D-cache for the first 64 KiB, the rest uncached and shared with the units |
| NPU | 16 x 16 int8 PEs, output stationary, in 4 banks of 4 x 16. Generation uses one bank (split-K matvec): 64 MACs per cycle, matching the 64 B/cycle memory port. The prompt uses all 4, one token each, sharing the weights: 256 MACs per cycle. Per-row and per-vector rescale to Q16.16 |
| VPU | 16 int32 lanes (two shared multipliers each), 4 KiB SRAM operand buffers, sequential divide and square root: dequant, rmsnorm, quantize, RoPE, softmax, SiLU, add, argmax |
| Copy engine | DMA, 64 B per beat |
| Interconnect | 512-bit AXI, 6 masters; memory model with DDR4 or DDR5 timing, or a fixed latency with jitter |

<details>
<summary>NPU and VPU</summary>

![Block diagram of the NPU](docs/npu-diagram.svg)

![Block diagram of the VPU](docs/vpu-diagram.svg)

</details>

Details: [docs/spec.md](docs/spec.md). Decisions and what each step found:
[docs/design-log.md](docs/design-log.md).

## Results

Cycles per generated token (decode), stories15M, DDR4-2400 timing ([docs/dram.md](docs/dram.md),
`make dram`). Every output matches the reference.

| | CPU only | CPU + NPU | CPU + NPU + VPU |
|---|---:|---:|---:|
| Per token | 56.2M cycles | 2.22M cycles | **308K cycles** |
| Speedup | 1x | 25x | **182x** |
| At 131 MHz | 2.3 tokens/s | 59 tokens/s | **425 tokens/s** |

Where a token goes (CPU + NPU + VPU):

| | Cycles | |
|---|---:|---|
| NPU busy | 282.1K | 270K beats read: the port is 96% busy while it runs |
| VPU busy | 33.4K | norms, quantize, softmax, SiLU, RoPE, argmax |
| Both busy | -8.3K | attention heads, RoPE |
| Neither | 0.9K | issuing commands, reading the token |
| Floor | 261K | weight bytes / 64 B per cycle; 237K without row padding |

- The NPU alone takes the matvecs (25x); the CPU then spends 1.9M cycles per
  token on quantize, SiLU, norms and softmax. The VPU takes those.
- The units overlap where the data allows: the NPU scores the next attention
  head while the VPU does the last one's softmax. The rest of a token is mostly
  a serial chain. Of the 47K above the floor, 25K is the VPU alone and 21K is
  the NPU's own overhead (x, scales, KV cache, pipeline fill).

### How much the memory matters

| Memory | CPU only | CPU + NPU + VPU | Speedup | Tokens per second |
|---|---:|---:|---:|---:|
| **DDR4-2400, 19.2 GB/s** | 56.2M cycles | 308K cycles | **182x** | 425 |
| DDR5-4400, one 32-bit half, 17.6 GB/s | not run | 311K cycles | – | 421 |
| DDR4-2400, 16 bits, 4.8 GB/s | not run | 569K cycles | – | 230 |
| Fixed latency, 30 cycles (229 ns) | 97.0M cycles | 315K cycles | 308x | 416 |

- The accelerated chip barely changes: its own port (8.4 GB/s) is the limit, not the DRAM.
- The core alone waits for about one 4-byte weight load at a time, so a slow memory flatters
  the speedup. DDR4 answered it in 65 ns.
- The fixed latency is the simulator's default and what `make results` uses
  ([docs/results.md](docs/results.md)). Tables below say so where they use it.

### Guessing tokens (speculative decoding)

The CPU guesses up to 3 next tokens, from the text so far and a 512 KB table of common
sequences. One NPU pass checks them all (matmul mode); the first wrong one ends the pass.
Same output, no RTL change ([design log](docs/design-log.md), step 22).

| 60 prompts kept out of the table | Speedup | Tokens per second at 131 MHz, fixed latency |
|---|---:|---:|
| stories15M | **1.39x** | 416 -> about 575 |
| SmolLM2-135M chat | **1.36x** | 53 -> about 73 |
| SmolLM2-360M chat | **1.33x** | 21 -> about 28 |

Computed from the reference's passes and their cost on the RTL. Measured on the RTL
itself: 1.40x over 8 stories. The other tables here are without guessing.

### Chat models on the same RTL

SmolLM2-Instruct, 135M and 360M parameters (9x and 24x the weights), run with no RTL
change, bit-exact against the reference (DDR4 timing):

```
What is the capital of France?  ->  The capital of France is Paris.
```

| | 135M | 360M |
|---|---:|---:|
| Layers, dim, FFN | 30, 576, 1536 | 32, 960, 2560 |
| Per generated token | 2.40M cycles | 6.20M cycles |
| At 131 MHz | 55 tokens/s | 21 tokens/s |
| Question to the first new token | 193 ms | 497 ms |
| Right answers, 60 sums | 33 | **46** |
| Right answers, 40 facts | 33 | **40** |

([Design log](docs/design-log.md), steps 19, 20 and 23.)

`make chat` holds a conversation with the 360M (`CHAT=smollm2`: the 135M): one simulation, earlier messages stay in
the SoC's KV cache, and every answer is checked against the reference. Simulated,
a short answer takes about 1 to 2 minutes. The context is 512 tokens.

### Prompt (prefill)

Prompt tokens are known in advance, so those before the last skip the
classifier and run 4 at a time, sharing every weight beat (matmul mode).
stories15M, 64-token prompt (`make llm-sim LLM_BENCH=1`), CPU + NPU + VPU, fixed latency:

| | Like generation | No classifier | + Matmul mode | + Heads overlap |
|---|---:|---:|---:|---:|
| Cycles per prompt token | 324.5K | 154.4K | 67.1K | **64.7K** (5.0x) |
| ... NPU / VPU | | 117.5K / 36.6K | 30.3K / 36.5K | 30.6K / 36.8K |
| Prompt to the first new token, at 131 MHz | 159 ms | 77 ms | 35 ms | **34 ms** |

With DDR4 timing: 56.7K cycles per prompt token, first new token after 30 ms.

The NPU's part is 3.9x shorter; the VPU, still one token at a time, is now
the larger part.

## Clock and area (OpenROAD, Nangate45)

Open 45 nm library, typical corner, `scripts/orfs/run.sh`. Buffers are
built from flip-flops (no SRAM macros), so the NPU's area is high. The VPU's are left out
as SRAMs, and paths through them are not timed.

| Block | Area | Clock | |
|---|---:|---:|---|
| Core | 0.456 mm² | **131 MHz** | placed and routed (GDS); 136 MHz before layout |
| NPU | 1.014 mm² | 275 MHz | synthesis, clock gated; about 0.75 mm² with SRAM macros (estimate). Without gates: 1.213 mm², 261 MHz |
| VPU | 0.653 mm² + SRAMs | 132 MHz | synthesis at full size, clock gated; about 0.8 mm² with its SRAMs (estimate). Without gates: 0.693 mm², 126 MHz |

- One clock, set by the core: **about 425 tokens per second** (131 MHz /
  308.0K cycles).
- The VPU was first at 66 MHz: its multipliers are shared, so timing sees
  every op's worst chain at once (two or three products per cycle for
  NORM and SiLU). Registering every product brought it to 137 MHz with short
  buffers for +0.6% cycles ([design log](docs/design-log.md), step 12). At full
  size it needs the clock gates to keep up with the core: 126 -> 132 MHz.
- Estimates: flip-flops at about 4.5 µm² per bit, 45 nm SRAM at about
  0.5-1 µm² per bit. The buffers don't change the clock: the lanes set it.

## Energy (estimate)

A real run is replayed through the gate-level netlists, every net's toggles
are counted, and OpenROAD turns them into power ([docs/power.md](docs/power.md),
`make power`). stories15M, one generated token at 131 MHz, DDR4-2400 timing:

| | CPU only | CPU + NPU + VPU | |
|---|---:|---:|---|
| On chip | 33.4 mJ | **0.37 mJ** | 89x less |
| ... with DRAM (10 to 20 pJ/bit) | 34.8 to 36.1 mJ | 1.8 to 3.2 mJ | 19x to 11x less |
| Average power on chip | 78 mW | 159 mW | |

- The units draw more power but finish 182x sooner. DRAM, about the same in
  both, is now the larger part.
- With the fixed 30-cycle latency it was 136x: the core alone took 51.3 mJ, mostly waiting.
- DRAM counts the bytes asked for. In whole 64-byte bursts, which the core alone mostly
  throws away, the chip with DRAM uses 30x to 23x less.
- **Clock gating halved it** (0.72 -> 0.37 mJ on chip, same cycles). The first
  measurement showed an idle NPU using 77% of its busy power; synthesis now turns
  the registers' enables into 486 clock gates, with no RTL change. The gated
  netlists match the RTL on the model run and the units' whole test suites.
- The core is not gated: it is now 39% of the on-chip energy, mostly waiting.
- Not counted: glitches, the bus, the caches' logic, SRAM leakage.

## Interfacing with an out-of-order core

The first version left the core unchanged and worked around it: a router
split its one data port, the bridge held MMIO writes until earlier writes
were acknowledged, results were read through an address that depended on
the DONE value, and polls were chained the same way (a plain spin loop kept
its own doorbell from leaving). The core now does this itself:

| Core | Software |
|---|---|
| Two data ports: cached below 64 KiB, uncached above | Shared buffers above 64 KiB |
| MMIO loads only at the ROB head, after older stores have left | A plain poll loop |
| FENCE waits until every earlier store is acknowledged | Fence before a command that reads what the CPU wrote; `soc_wait` ends with one |
| Stores leave only after commit | Commands are stores, so never speculative |

With the NPU and VPU, cycles per token did not change (318K). The `order` test reads
stale data without the fences (62 of 64 with slow MMIO), and the model's
tokens go wrong without the one in `soc_wait`.

## Verification

- **Reference**: a Python fixed-point model (`ref/`) whose integer ops are
  the hardware contract. Its float version matches llama2.c's `run.c`; fixed
  point agrees with float on 97.5% of next-token argmaxes.
- **C model**: the same ops in C, bit-exact with Python natively and on the
  SoC.
- **Units**: self-checking programs on the SoC: MMIO, ordering rules, copy
  engine, NPU (10 shapes, matmul with 1 to 4 vectors, queued commands,
  waits, bad commands), VPU (127
  commands, all 9 ops against the C ops).
- **End to end**: tokens and a hash of the logits (`LLM_ALL=1`: at prompt
  positions too) equal the reference in
  all three configurations, with memory latency 1 to 100, jitter, slow
  writes, a 1-wide core and slow MMIO.
- **DRAM timing**: every command of the model is checked against the DDR4 and DDR5 timing
  rules by a separate script (`make dram-test`); 16 planted timing bugs are caught.
- **Core**: its test programs and random programs through the SoC, commit
  trace compared with a reference ISS.

## Not done

- **Physical design**: only the core is laid out, with default settings
  (it misses its 7.5 ns target by 0.15 ns); one corner; no SRAM macros.
- **Clock gating the core**: only the NPU and VPU are gated (see Energy).
- **Row padding**: weight rows are padded to 64 bytes (288 -> 320), 9% of
  the weight traffic. The array idles for the padding too, so removing it
  needs a new schedule (a column starts its next row mid-beat), not only
  packed rows.
- **Overlapping two prompt batches**: a timing model gives about 1.26x on the
  prompt, nothing for generation; not built ([design log](docs/design-log.md), step 18).
- **Prompt on the VPU**: it takes one token at a time, now over half of a
  prompt token's cycles.

## Layout

```
rtl/           soc_top, AXI bridges, arbiter, uncached decode,
               MMIO block, command queue, copy engine, NPU, VPU
tb/            testbench (counters, console), AXI memory model, DRAM timing
sw/llm/        the model in C: fixed-point ops, forward pass (CPU, NPU, NPU + VPU builds)
sw/common/     soc.h: MMIO addresses, commands, wait and fence
sw/soc_tests/  self-checking tests of MMIO, ordering, copy engine, NPU, VPU
sw/tests/      programs compared with the reference ISS (plus core/sw/tests)
ref/           Python reference: float model, fixed-point model, ops, image export
tests/         tests of the reference and the C ops
scripts/       ISS with the SoC's memory map, run report, results table, OpenROAD runs, energy, downloads
docs/          spec, design log, results, energy, block diagrams
```

## Running

Requires Verilator 5, a RISC-V GCC (`riscv64-unknown-elf-gcc`), Python 3
with numpy and pytest.

```sh
git clone --recursive https://github.com/steve-cho0101/heterogeneous-llm-soc
make models                     # download stories15M and its tokenizer (not committed)

make demo                       # type a prompt, watch it write (STEPS=60 tokens, at most 256)
make chat-model chat            # download SmolLM2-360M (724 MB), chat with it (LIMIT=60 tokens per answer)
make chat-model chat CHAT=smollm2   # the 135M one (270 MB): faster to simulate, weaker answers
make draft                      # tables of guessed tokens for the downloaded models (~10 min); demo and chat use them
make llm-sim LLM_VPU=1 LLM_MODEL=stories15M MAX_CYCLES=20000000   # NPU + VPU, ~3 min (LLM_DRAFT=1: guess tokens)
make llm-sim LLM_NPU=1 LLM_MODEL=stories15M MAX_CYCLES=60000000   # NPU only
make llm-sim LLM_MODEL=stories15M LLM_STEPS=2 MAX_CYCLES=600000000   # CPU only
make llm-sim LLM_NPU=1 LLM_PROF=1 ...   # NPU build, CPU time per kind of op
make results                    # all three configurations, both models (~11 min)

make dram                       # the models on DDR4 and DDR5 timing (~12 min); DRAM=ddr4 works on any simulation target
make dram-test                  # the DRAM model against the timing rules

make power                      # energy per token (Docker, netlists from scripts/orfs/run.sh)

make draft-test                 # guessed tokens with the small models
make soc-test                   # MMIO, copy engine, ordering rules, NPU, VPU
make soc-test MMIO_LAT=60       # slow MMIO reads: results go stale without the fences
make test                       # the core's programs, commit trace vs the reference
make random N=100               # random programs (data cached)
make urandom N=100              # ... data uncached
make lint

make ref-test                   # reference: op tests, golden tokens
make ref-float-check            # float reference vs llama2.c run.c
make ref-compare                # fixed point vs float
make ref-chat                   # the same chat in the fixed-point reference, no RTL
make llm-sim LLM_VPU=1 LLM_MODEL=smollm2 LLM_PROMPT="What is the capital of France?" MAX_CYCLES=1000000000   # ... on the RTL, ~2 min
make llm-host                   # the C model natively, vs the reference
```

Memory model: `DRAM=ddr4` (or `ddr5`, `ddr4x32`, `ddr4x16`), or a fixed `MEM_LATENCY=30`, `JITTER=`, `WR_DELAY=`, `MEM_QUEUE=64`;
core: `WIDTH=`, `PRED=`, `MSHRS=`; `MMIO_LAT=`.
