# Design specification

A heterogeneous SoC: the 2-wide out-of-order RISC-V core (in `core/`, a git
submodule) runs the program, an NPU does the matrix multiplies, and a VPU
does the element-wise math, together running a small LLM. Built and verified
in simulation first, then run briefly on an AWS F2 FPGA.

## Goals

- Generate text with a ~15M-parameter model, int8, on the CPU + NPU + VPU
- Bit-exact against a Python reference of the same fixed-point model
- Measure cycles per token: CPU only, CPU + NPU, CPU + NPU + VPU
- Leave the core unchanged: everything new sits outside `core/`
- Run once on AWS F2 and record tokens per second

Not goals: training, floating point, batch serving, an OS, a long FPGA
campaign (F2 time is paid by the hour).

## System

```
               +-----------------------------+
               |  2-wide OoO core (core/)    |
               |  I-cache        D-cache     |
               +----+---------------+--------+
                    |               |  uncached range bypasses the D-cache
                    v               v
   +----------------------------------------------------------+
   |               AXI interconnect                           |
   +---+-------------+---------------+---------------+--------+
       |             |               |               |
       v             v               v               v
   +--------+   +----------+    +---------+    +----------+
   | Memory |   | MMIO regs|    |   NPU   |    |   VPU    |
   | (DDR)  |   |          |    |  + DMA  |    |  + DMA   |
   +--------+   +----------+    +---------+    +----------+
                                 NPU and VPU DMAs are also masters
                                 on the interconnect, reading and
                                 writing memory directly
```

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
| Classifier | | int8 matvec (288 x 32000) | |
| Argmax | | | max with index over 32000 logits |
| Detokenize, loop control | yes | | |

The CPU is the controller: it walks the layers, sends commands, and does the
cheap serial parts. Argmax is on the VPU because on the CPU it would be
32000 uncached loads per token. CPU only (no NPU or VPU) runs the same
program with software routines, as the baseline; its weights are uncached
like everyone's (only 64 KiB is cacheable, see the memory map), and the
results say so.

## NPU

A 16 x 16 systolic array of int8 multipliers with int32 accumulators
(output-stationary), with a DMA that streams operands from memory.

Text generation multiplies a matrix by one vector per token, and each
weight byte is used once: a matvec is limited by memory bandwidth, one byte
per MAC. The NPU's weight port is 512 bits (64 B per cycle, the width of the
F2 DDR port), so a matvec runs at most 64 MACs per cycle whatever the array
size.

| Mode | Use | How | MACs per cycle |
|---|---|---|---|
| Split-K matvec | generation (one token) | 4 array rows each take 1/4 of the input length, 16 outputs at a time; an adder tree sums the 4 partial results | 64 (memory bound) |
| Matmul (optional, built last) | prompt processing (many tokens) | standard: rows are tokens; weights reused across tokens | up to 256 |

At 64 MACs per cycle a token takes about 240K cycles of matvec (144K of them
the classifier), against about 15M multiply-adds of software on the CPU
(measured in step 5: the NPU is busy 280K cycles per stories15M token). The
prompt can be processed one token at a time with matvec, as llama2.c does,
so matmul mode is only a speedup.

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
(`s_stride` 0). Bytes past `cols` in `w` and `x` are ignored, rows past
`rows` in y's last beat are not written. So the image pads weight rows to
64 bytes, and the K cache pads each head's row to 64 bytes. Results are
int32 Q16.16 (`matvec` in the reference): quantizing needs the whole
vector's maximum, so it is a VPU step.

## VPU

16 lanes of int32 fixed-point arithmetic, with its own DMA, plus a scalar
unit (integer square root and division) for the one value per vector that
needs it. Each command loads its operands into 4 KiB local buffers (any
alignment), makes one or more passes over them, and writes the result
(`rtl/vpu.sv`; vectors up to 1024 elements, argmax any length):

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
waits (wait field) for every NPU command issued before it and the reverse;
the CPU waits only to read a value: a quantize scale for the next matvec's
command, and the token.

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

The core is out of order and its loads are speculative, so the interface is
designed to be safe without changing the core:

- **Commands are stores.** The core sends a store to memory only after it
  commits, so a command is never sent on a wrong path.
- **Reads have no side effects.** A speculative or repeated MMIO load is
  harmless.
- **Completion is a counter, not a flag.** Each unit counts finished
  commands. The CPU waits until the count reaches the number it issued. A
  load that runs early just reads an old count and the loop reads again.
  (A done flag could be read before the command even started.)
- **Commands are queued.** Each unit has a command queue; a store to a full
  queue waits. Each command has a "wait until the other unit's count
  reaches N" field, so the CPU queues a whole layer of NPU and VPU commands
  and polls once, instead of paying a round trip per command (about 400
  commands per token; estimate, measured in step 7).
- **Results are read after the count, by address dependency.** The core
  sends a load as soon as its address is known, even past an unresolved
  branch, and `FENCE` is a no-op, so a result load after the poll loop could
  run before the final count returns (legal under RVWMO). The wait routine
  (inline asm) returns `count - target`, always 0, and the caller adds it to
  the result pointer: the result load cannot issue until the count is back.
  Measured (copy engine, slow MMIO reads): 60 of 64 results read without
  the dependency were stale; none with it.
- **Poll loads are chained the same way.** The core sends a committed store
  only when no load is ready to issue (or its store queue is full). Once the
  predictor learns a spin loop, poll loads keep coming and the doorbell
  stores before the loop never leave: the copy test hung. Each poll's
  address depends on the previous count (`soc_wait` in `sw/common/soc.h`),
  so one poll is in flight at a time and stores drain meanwhile.
- **Don't read back a register just written.** The core forwards a store's
  data to a younger load of the same address without going to the bus, for
  any address.
- **No caches between the CPU and the accelerators.** Shared buffers are in
  the uncached range, so nothing needs flushing.
- **Writes reach memory before the command does.** The CPU's uncached path
  waits for all its outstanding writes to be acknowledged before sending an
  MMIO write. Each accelerator waits for its own writes before advancing its
  count.
- **Uncached reads wait for uncached writes.** The LSQ counts a store as in
  memory once the port accepts it, but AXI does not order reads against
  writes. The uncached path holds every read while any of its writes is
  unacknowledged, so a load after a store to the same address sees it.

## Core configuration

The core is used as is, from the submodule:

- `PRED=1` (bimodal) on the FPGA: TAGE is 40% of the core's cells, and the
  CPU's code here is simple loops. TAGE stays available for simulation.
- `WIDTH=2`.
- The I-cache and D-cache from the core repo; a router in front of the
  D-cache sends the bypass ranges straight to the interconnect.
- The core's data response port has no ready signal, so the router merges
  D-cache and uncached answers through a small queue (at most 8 reads are
  outstanding: the load queue's size).
- Bridges turn the core's request/response ports into AXI. Data reads carry
  ids and may return out of order, as the LSQ already allows.

## FPGA (AWS F2)

- **Device**: AMD Virtex UltraScale+ VU47P, with 64 GiB DDR4 and 16 GiB HBM
  per FPGA.
- **Memory**: DDR4 through the shell's `sh_ddr` (512-bit AXI4). No HBM: its
  AXI3 ports run at 450 MHz, and AWS recommends VCS or Questa to simulate it
  (XSIM has HBM bugs).
- **Clocks**: every shell interface is on `clk_main_a0` (250 MHz), which the
  core will not reach. The whole SoC runs on one slower clock from
  `AWS_CLK_GEN`, with one clock crossing (AXI clock converters) at the shell
  boundary and none inside the SoC.
- **Host**: loads program, weights and prompt over the shell's PCIe AXI
  port, releases reset, reads the text back.
- **Flow**: the SoC is verified in Verilator up to its own top level. The
  shell's simulation model needs XSIM, VCS or Questa, so only the shell
  wrapper is simulated in XSIM. Vivado builds and AFI creation run on a
  cheaper EC2 instance with the FPGA Developer AMI; F2 hours are only for
  the run.

## Verification

1. **Python reference**: the fixed-point model, layer by layer, with every
   intermediate vector saved.
2. **Unit testbenches**: the NPU and VPU, each against the reference's
   operations, with random sizes, strides and values.
3. **Interconnect tests**: ordering rules above (write then doorbell; count
   polled early; result read without the address dependency must fail;
   uncached store then load to the same address).
4. **Small model in simulation**: a 2-layer, width-64 model with random
   weights, end to end, compared vector by vector with the reference.
5. **stories15M in simulation**: a few tokens, compared token by token
   (one token for the CPU-only baseline).
6. **FPGA**: the same prompt, compared with simulation.
7. **The core's own tests** still pass through the new SoC (memory map,
   bridges).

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
   `rtl/npu.sv`, `make llm-sim LLM_NPU=1`; matmul mode later, if time)
6. VPU: operations, DMA, unit tests; element-wise steps offloaded (done:
   `rtl/vpu.sv`, `make llm-sim LLM_VPU=1`)
7. Full system in simulation: small model bit-exact, then stories15M; cycles
   per token for the three configurations
8. AWS F2: core clock in Vivado, shell wrapper (XSIM), host program, build
   on a non-F2 instance, run, tokens per second
9. Results and write-up

## Open questions

- **SoC clock**: the core's critical path is long (150 gate levels in
  Yosys); its FPGA clock is unknown until Vivado reports it.
- **DDR bandwidth**: 64 B per cycle is the port's width; what DDR4 actually
  sustains at the SoC clock is measured in step 8. One beat per cycle needs
  about latency-many reads in flight: the memory model takes 64
  (`MEM_QUEUE`); with 16 the NPU got half the bandwidth (step 5). How many
  the F2 DDR path accepts is to be measured.
- **Simulation speed**: the core alone runs about 0.9M cycles/s in Verilator
  with caches (measured), and its commit trace is about 60 bytes per cycle.
  A stories15M token is about 240K NPU cycles plus CPU work; a CPU-only token
  is about 75M+ cycles (an int8 dot product takes about 10 instructions per
  MAC), minutes per token. Long runs turn the trace off and use the small
  model.
