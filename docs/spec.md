# Design specification

A heterogeneous SoC: the 2-wide out-of-order RISC-V core (in `core/`, a git
submodule) runs the program, an NPU does the matrix multiplies, and a VPU
does the element-wise math, together running a small LLM. Built and verified
in simulation; the AWS F2 wrapper is written and simulated, not yet run on
an FPGA (steps 8 and 21).

## Goals

- Generate text with a ~15M-parameter model, int8, on the CPU + NPU + VPU
- Bit-exact against a Python reference of the same fixed-point model
- Measure cycles per token: CPU only, CPU + NPU, CPU + NPU + VPU
- Change the core only where the interface needs it (step 10): an uncached
  port, MMIO loads only at the ROB head, a FENCE that waits for write
  acknowledgements
- Run once on AWS F2 and record tokens per second (not done: step 8)

Not goals: training, floating point, batch serving, an OS, a long FPGA
campaign (F2 time is paid by the hour).

## System

![Block diagram of the SoC](soc-diagram.svg)

On the FPGA the host (the F2 instance's CPU) loads the program, weights and
prompt into memory over PCIe, releases the core from reset, and reads the
generated text back.

## The model

`stories15M` from llama2.c (trained on TinyStories): a Llama-style
transformer.

| Parameter | Value |
|---|---|
| Layers | 6 |
| Model width | 288 |
| Heads | 6 (48 per head) |
| FFN width | 768 (SwiGLU) |
| Vocabulary | 32000 |
| Context | 256 tokens |
| Parameters | ~15M (the embedding table is reused as the classifier) |
| Multiply-adds per token | ~15M: 6.0M in the layer weights, 9.2M in the classifier, plus attention (up to 0.9M at position 256) |

Generation is greedy (argmax), so a run is deterministic and can be compared
token for token. Weights and tokenizer are downloaded by a script, not
committed.

### Fixed point

The core has no FPU, so everything is integer. The exact definition is the
Python reference, [ref/fixed_ops.py](../ref/fixed_ops.py): one function per
NPU or VPU command, which the hardware must match bit for bit.

| Item | Format |
|---|---|
| Activations, residual stream | int32 Q16.16, saturating |
| Weights | int8, one scale per output row (max / 127) |
| Matvec input | int8, one scale per vector (VPU `quantize`); per head for q, K and V |
| Accumulation | int32 (exact: at most 127 x 127 x 768) |
| Scales | a pair (M, e) = M x 2^-e, M in [2^30, 2^31): a 31-bit mantissa and a shift. Products renormalize (`pair_mul`) |
| Rounding | round half up: (v + 2^(s-1)) >> s |
| KV cache | int8, one scale per (position, head) |

- **Matvec rescale**: two multiplies, the row's scale (a table stored with
  the weights) then the vector's scale; result Q16.16.
- **1/sqrt(head size)** is folded into Wq offline.
- **V scales** lie along the summed dimension of the weighted sum, so the
  VPU multiplies them into the softmax probabilities first, keeping 24
  fractional bits, before quantizing.
- **exp**: 2^(x log2 e), the fraction from a 257-entry table with linear
  interpolation (error under 1.5 LSB).
- **SiLU**: x times sigmoid from a 1025-entry table over [-16, 16)
  (error 1.2e-5).
- **1/sqrt (RMSNorm) and 1/x (softmax, quantize)**: exact integer square
  root and division of one scalar per vector, not tables: a sequential unit
  in the VPU, a few dozen cycles per vector.
- **RoPE**: a cos/sin table per position (Q2.30; 256 x 24 x 2 x 4 B = 48 KiB for stories15M) in
  memory, computed offline.
- **Reductions**: 64-bit.

Accuracy (`make ref-compare`), against the float model on 4 prompts:

| Measure | Result |
|---|---|
| Float model vs llama2.c `run.c` | same text, 100 tokens, 3 prompts |
| Fixed point vs float, argmax at each position (fed the float model's tokens) | 97.5% agree |
| Fixed point vs float, logit error (RMS / RMS) | 3.6% |
| Free run, "Once upon a time" | first 116 tokens identical |

The error is the int8 formats, not the integer arithmetic: rounding only to
int8 in float gives 97.3% and 3.3%. One scale per 32 activations instead of
per vector would gain about 1 point (design log, step 2).

## Who does what

| Step | CPU | NPU | VPU |
|---|---|---|---|
| Token embedding lookup | address of the row | | dequantize the int8 row |
| RMSNorm | | | sum of squares, integer sqrt and divide, scale |
| Quantize to int8 | | | max abs, requantize |
| Q, K, V, output, FFN projections | | int8 matvec | |
| RoPE | | | rotate pairs (cos/sin table in memory) |
| Attention scores, weighted sum | | int8 matvec over the cache | fold V scales into the probabilities |
| Softmax | | | max, exp, sum, divide |
| SiLU and gating | | | SiLU, multiply |
| Residual add | | | add |
| Classifier (not for prompt tokens before the last) | | int8 matvec (288 x 32000) | |
| Argmax | | | max with index over 32000 logits |
| Detokenize, loop control | yes | | |

The CPU is the controller: it walks the layers, sends commands, and does the
cheap serial parts. Argmax is on the VPU because on the CPU it would be
32000 uncached loads per token. CPU only (no NPU or VPU) runs the same
program with software routines, as the baseline; its weights are uncached
like everyone's (only 64 KiB is cacheable, see the memory map), and the
results say so.

## NPU

![Block diagram of the NPU](npu-diagram.svg)

A systolic array of int8 multipliers with int32 accumulators
(output-stationary), with a DMA that streams operands from memory: 16 x 16
PEs in 4 banks of 4 x 16. One bank does a matvec; matmul mode uses all four,
one prompt token each.

Generating a token multiplies each matrix by one vector, so each weight
byte is used once: one byte per MAC. The memory port is 64 B per cycle (the
F2 DDR port's width), so a matvec runs at most 64 MACs per cycle whatever
the array size: one bank. A stories15M token is 261K weight beats (the
NPU is busy 281K cycles).

Prompt tokens are all known, so they can share each weight byte. Matmul
mode gives the same weight beat to 4 banks: 4 tokens, 256 MACs per cycle, in
about the time of one. The walk, the weight registers and the row scales are
shared; each bank has its own input, sums, vector scale, rescale and output
beat. Generation has one token at a time and uses one bank.

Split-K as built (`rtl/npu.sv`): a group is 16 output rows; each step loads
one 64-byte weight beat (one row, one tile of 64 inputs) into that row's
column. Array row i takes bytes 16i..16i+15 of every tile, so the K split
is interleaved per tile and memory is read in whole beats. Input bytes move
one column per step (the systolic skew); each column's 4 partial sums are
added when it starts its next group, one output per step into one rescale
pipeline. Rows past the end are zero steps (no read).

Command MATVEC (opcode 1): `w, w_stride, rows, cols, x, rm, re, s_stride,
vm, ve, y`. `w`, `w_stride`, `x`, `y` are multiples of 64; `cols` ≤ 1024;
row scales per row (`s_stride` 1, 64-byte aligned) or one for all
(`s_stride` 0). `vm`, `ve` are the vector scale's addresses (word
aligned), so a VPU quantize can supply it. Bytes past `cols` in `w` and `x`
are ignored; rows past `rows` in y's last beat are not written. The image
pads weight rows and the K cache's head rows to 64 bytes. Results are
int32 Q16.16 (`matvec` in the reference): quantizing needs the whole
vector's maximum, so it is a VPU step.

Command MATMUL (opcode 2): MATVEC's arguments with `s_stride | n << 8`
(n = 1 to 4 vectors), then `x_stride, y_stride` (bytes, multiples of 64).
Vector t is at `x + t x_stride`, its scale at `vm + 4t`, `ve + 4t`, its result
at `y + t y_stride`. Same results as n MATVECs.

The prompt runs 4 tokens at a time, layer by layer. All 4 tokens' K and V
are in the cache before any of their attention; scores past a token's own
position are not read, and its probabilities there are zero, so the shared
matvecs over the cache give each token only its own past.

## VPU

![Block diagram of the VPU](vpu-diagram.svg)

16 lanes of int32 fixed-point arithmetic, with its own DMA, plus a scalar
unit (integer square root and division) for the one value per vector that
needs it. Each command loads its operands into 4 KiB local buffers (any
alignment), makes one or more passes over them, and writes the result
(`rtl/vpu.sv`; vectors up to 1024 elements, argmax any length).

- **Buffers**: SRAMs of 64-byte rows, one read and one write port each
  (`rtl/sram.sv`). Loads rotate each beat against the one before; a pass
  reads a row (16 lanes) per cycle, multiplies it the next and finishes and
  writes it the cycle after (NORM: a row every other cycle).
- **LUTs** (softmax exp, SiLU): 4 lookups per cycle; the LUT buffer has one
  copy per lookup, in even and odd rows, so words idx and idx + 1 are one
  read of each. Three finish stages; 7 cycles per row.
- **Lanes**: two 33 x 33 multipliers each, shared by every op; every
  product goes to a register (step 12: the VPU's clock matches the core's).

| Op | Command | Arguments | Does |
|---|---|---|---|
| 1 | `dequant` | q, n, m, e, y | int8 row with its scale to int32 (embedding) |
| 2 | `rmsnorm` | x, w, n, y, eps | x / rms(x) x weight |
| 3 | `quantize` | x, n, group, q, q_es, q_gs, sm, se, s_gs, inv127 (m, e) | int32 to int8, one scale per group; strided output (K rows, V^T columns) |
| 4 | `rope` | x, cos, sin, n, hs, y | rotate pairs by the position's cos/sin row |
| 5 | `softmax` | x, n, y, lut, log2e, exp2_bits | max, exp, sum, divide |
| 6 | `mul_scales` | x, m, e, n, out_frac, y | times a scale per element (V scales into probabilities) |
| 7 | `silu_mul` | a, b, n, y, lut, sig_range, sig_step_bits | SiLU(a) x b |
| 8 | `add` | a, b, n, y | saturating add (residual) |
| 9 | `argmax` | x, n, y | index of the first largest value |

Vector outputs are 64-byte aligned. With both units, each VPU command
waits (wait field) for every NPU command issued before it, except ones whose
results it doesn't use (the next head's scores, step 18), and the reverse.
Matvecs read their vector scale where the quantize wrote it, so the CPU
waits only for the token (argmax).

## Memory map

| Range | What | D-cache |
|---|---|---|
| `0x0000_0000` – `0x0000_FFFF` | Program, stack, CPU data (64 KiB) | cached |
| `0x1000_0000` | Test exit (TOHOST, as in the core repo) | bypass |
| `0x2000_0000` – `0x2000_FFFF` | MMIO: system block, NPU, VPU, copy engine | bypass |
| `0x4000_0000` – `0x7FFF_FFFF` | Weights, tokenizer, KV cache, activation buffers shared with the NPU and VPU | bypass |
| anything else | Decode error: reads 0, writes dropped | bypass |

The core's reset PC is 0. The memory behind both cached and shared ranges is
the same DDR; only the CPU's view differs.

The cached range is fixed by the core: both caches treat `addr < RAM_BYTES`
(64 KiB, a `core_pkg` constant) as cacheable, and changing it would change
the core. 64 KiB holds the code and stack; everything large is in the shared
range.

### MMIO

One 4 KiB window per unit: `0x2000_0000 + 0x1000 * k`. 32-bit registers.

| k | Unit | Registers |
|---|---|---|
| 0 | System | `0x00` CONSOLE (W, low byte), `0x04` MARK (W, testbench prints the cycle), `0x08` ID (R, `0x534F4331`), `0x10`/`0x14` CYCLE lo/hi (R) |
| 1 | NPU | unit registers (below) |
| 2 | VPU | unit registers |
| 3 | Copy engine | unit registers; a DMA that copies memory to memory, to test the interface before the NPU |

Unit registers (`rtl/cmd_queue.sv`, shared by every unit):

| Offset | Name | |
|---|---|---|
| `0x0` | CMD | W: push one command word; waits while the 64-word FIFO is full |
| `0x4` | DONE | R: commands finished, their writes acknowledged (wraps) |
| `0x8` | ACCEPTED | R: commands started |
| `0xC` | STATUS | R: sticky error bits (bit 0: bad command) |

Command: word 0 header (`[7:0]` opcode, `[10:8]` unit to wait on, 0 = none,
`[15:12]` words, 2–15), word 1 the wait count, then arguments. It starts
when all its words are in and the named unit's DONE ≥ the wait count
(modulo 2^32). Copy engine: opcode 1, `src, dst, bytes`, all multiples of
64. A bad command sets STATUS and still counts as done, so nothing waits
forever.

## Talking to the accelerators

The core is out of order and its loads are speculative. The interface is
safe by its design, plus three things the core does for it (step 10):

- **Commands are stores.** The core sends a store to memory only after it
  commits, so a command is never sent on a wrong path.
- **Reads have no side effects.** A speculative or repeated MMIO load is
  harmless.
- **Completion is a counter, not a flag.** Each unit counts finished
  commands. The CPU waits until the count reaches the number it issued. A
  load that runs early just reads an old count and the loop reads again.
  (A done flag could be read before the command even started.)
- **Commands are queued.** A store to a full queue waits. Each command can
  wait for another unit's count, so the units chain a whole token and the
  CPU polls once per token.
- **MMIO loads are not speculative.** The core sends a load to
  `0x1000_0000`–`0x3FFF_FFFF` only from the ROB head, after every older
  store has left: polls go in order, a spin loop can't hold back its own
  doorbell, and a register just written is read from the device, not
  forwarded.
- **Results are read after a fence.** Shared loads may still run ahead (past
  the poll loop's branch), so `soc_wait` ends with `FENCE`; the core
  dispatches it only once everything older is done. Measured (slow MMIO
  reads): 62 of 64 results stale without it, none with it.
- **Writes reach memory before the command does.** The CPU fences between
  writing data and the command that reads it: `FENCE` also waits until
  every uncached write is acknowledged (`word_axi` passes AXI write
  responses back). Each accelerator waits for its own writes before
  advancing its count.
- **No caches between the CPU and the accelerators.** Shared buffers are in
  the uncached range, so nothing needs flushing.
- **Uncached reads wait for uncached writes.** AXI does not order reads
  against writes, so `word_axi` holds every read while any of its writes is
  unacknowledged: a load after a store to the same address sees it.

## Core configuration

The core comes from the submodule, with the step 10 changes:

- `PRED=1` (bimodal) on the FPGA: TAGE is 40% of the core's cells, and the
  CPU's code here is simple loops. TAGE stays available for simulation.
- `WIDTH=2`.
- The I-cache and D-cache from the core repo. The core sends addresses
  below 64 KiB to the D-cache and the rest to its uncached port.
- Bridges turn the core's request/response ports into AXI. Data reads carry
  ids and may return out of order, as the LSQ already allows.

## FPGA (AWS F2)

Wrapper, host program and build scripts are in `fpga/` ([how to run
them](../fpga/README.md)), tested in Verilator (step 21). Not yet built in
Vivado or run. Results are in cycles.

- **Device**: AMD Virtex UltraScale+ VU47P, with 64 GiB DDR4 and 16 GiB HBM
  per FPGA.
- **Memory**: DDR4 through the shell's `sh_ddr` (512-bit AXI4). No HBM: its
  AXI3 ports run at 450 MHz, and AWS recommends VCS or Questa to simulate it
  (XSIM has HBM bugs).
- **Clocks**: every shell interface is on `clk_main_a0` (250 MHz), which the
  core will not reach. The whole SoC runs on one slower clock from its own
  clock block (`soc_clk.sv`: 1000 MHz / `SOC_DIV`, 50 MHz by default, or half
  of it at run time). One clock crossing (async FIFOs) at the SoC's boundary,
  none inside.
- **Host**: `soc_host` clears DDR in hardware (whole lines: its ECC needs
  them), loads program, weights and prompt over PCIe (BAR4), releases reset
  through registers (BAR0), and reads text and cycle marks from a FIFO.
- **Flow**: all of it is simulated in Verilator with mocks of the shell, the
  DDR controller and the clock block, not with AWS's own models (they need
  XSIM, VCS or Questa). Vivado builds run on a cheaper EC2 instance with the
  FPGA Developer AMI; F2 hours are only for the run.

## Verification

As built:

1. **Python reference**: the fixed-point model; its ops (`ref/fixed_ops.py`)
   are the contract, with golden hashes in `tests/`. The C ops match them
   natively (ctypes tests).
2. **Unit tests on the SoC** (`sw/soc_tests/`, `make soc-test`): MMIO,
   ordering rules, copy engine, NPU (10 shapes, matmul with 1 to 4 vectors,
   queued, waits, bad commands), VPU (127 commands against the C ops). Self-checking programs, not
   separate testbenches: they exercise the real command path.
3. **Ordering**: without the fences a result read goes stale (`order`
   test, slow MMIO), and without the one in `soc_wait` the model's tokens
   are wrong. The core's own tests check its side (step 10).
4. **Small model** (2 layers, random weights) and **stories15M** (8
   tokens) end to end: tokens and a hash of the logits equal the
   reference, in all three configurations, under latency 1 to 100, jitter,
   slow writes, a 1-wide core, slow MMIO.
5. **The core's own tests** and random programs through the SoC, commit
   trace against the ISS.
6. **FPGA wrapper**: `make f2-test`: the SoC's tests and small models at five
   clock ratios with slow and stalling DDR, and stops mid-run. AWS's
   parts are mocks. On hardware: not done.

## Build steps

1. Repo, submodule, build system; the core runs its test programs in the new
   SoC (behind AXI bridges, with a memory model) (done)
2. Python reference: download stories15M, quantize, fixed-point forward pass,
   small random model (done: `ref/`)
3. CPU-only inference in C on the core (small model): the baseline (done:
   `sw/llm/`)
4. MMIO, uncached router, ordering rules (done: `rtl/mmio.sv`,
   `rtl/uc_demux.sv`, `rtl/cmd_queue.sv`, `rtl/copy_engine.sv`,
   `sw/soc_tests/`)
5. NPU: split-K matvec, DMA, unit tests; matmuls offloaded (done:
   `rtl/npu.sv`, `make llm-sim LLM_NPU=1`)
6. VPU: operations, DMA, unit tests; element-wise steps offloaded (done:
   `rtl/vpu.sv`, `make llm-sim LLM_VPU=1`)
7. Full system in simulation: small model bit-exact, then stories15M; cycles
   per token for the three configurations (done: `make results`,
   `docs/results.md`)
8. AWS F2: shell wrapper and host program (done in simulation, step 21);
   Vivado build on a non-F2 instance, run, tokens per second (not done)
9. Results and write-up (done: README, `docs/results.md`)
10. Core changes for the interface: uncached port, MMIO loads at the ROB
    head, FENCE; router and dependency tricks removed (done)
11. VPU buffers as single-port SRAMs, multipliers shared across ops: the
    VPU synthesizes (done)
12. OpenROAD on Nangate45: clock and area per block, the core placed and
    routed; VPU pipelined to the core's clock (done: `scripts/orfs/`)
13. Prompt tokens before the last skip the classifier; prefill and decode
    measured apart (done: `LLM_BENCH=1`)
14. Matmul mode: 4 NPU banks, the prompt 4 tokens at a time (done)

## Open questions

For the FPGA (not run yet):

- **SoC clock**: in 45 nm (step 12) the core and VPU both reach about
  132 MHz before layout (full size), the NPU 275 MHz; the FPGA clock is unknown until
  Vivado reports it.
- **DDR bandwidth**: one beat per cycle needs about latency-many reads in
  flight. The memory model takes 64 (`MEM_QUEUE`); with 16 the NPU got half
  the bandwidth (step 5). What the F2 DDR path sustains is unknown.
