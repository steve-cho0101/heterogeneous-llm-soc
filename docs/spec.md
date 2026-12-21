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

The core has no FPU, so everything is integer:

- **Weights**: int8, one scale per output row.
- **Activations into a matmul**: int8, one scale per vector, set from its
  largest value (the VPU finds it).
- **Accumulation**: int32 in the NPU.
- **Rescaling a matvec result**: two multiplies, the row's fixed scale (a
  table precomputed with the weights) then the vector's scale. A combined
  per-row scale would have to be recomputed every token (32000 rows for the
  classifier).
- **Reductions** (sum of squares, sums): 64-bit accumulators. Squares of
  Q16.16 values overflow int32.
- **KV cache**: int8, one scale per position. For the weighted sum over V the
  position's scale lies along the summed dimension, where the NPU cannot
  apply it, so the VPU multiplies it into the softmax probabilities before
  they are quantized.
- **Residual stream and everything between matmuls**: int32 fixed point
  (Q16.16).
- **Scales**: never floats; each is an int32 multiplier and a shift, as in
  integer-only inference.
- **Nonlinear functions** (exp, SiLU, 1/sqrt, 1/x, sin and cos for RoPE):
  lookup tables plus interpolation, identical in the VPU and the reference.

The Python reference implements exactly these steps, so hardware and
reference match bit for bit. A second check compares the fixed-point model's
tokens with the float model's to confirm quantization keeps the text sensible.

## Who does what

| Step | CPU | NPU | VPU |
|---|---|---|---|
| Token embedding lookup | copy a row | | |
| RMSNorm | | | sum of squares, 1/sqrt, scale |
| Quantize to int8 | | | max abs, requantize |
| Q, K, V, output, FFN projections | | int8 matvec | |
| RoPE | | | rotate pairs (sin/cos table) |
| Attention scores, weighted sum | | int8 matvec over the cache | fold V scales into the probabilities |
| Softmax | | | max, exp, sum, 1/x |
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
the classifier), against about 15M multiply-adds of software on the CPU. The
prompt can be processed one token at a time with matvec, as llama2.c does,
so matmul mode is only a speedup.

Commands: operand addresses, sizes, strides, scales and the mode. Results are
written back as int32 or, after requantization, int8.

## VPU

16 lanes of int32 fixed-point arithmetic, with its own DMA. Operations: add,
multiply, multiply by a scale and shift, max and sum reductions (64-bit
sums), max abs, argmax (max with its index), lookup-table functions (exp,
SiLU, 1/sqrt, 1/x), RoPE rotation, requantize to int8. Each command runs one
operation over a vector in memory.

## Memory map

| Range | What | D-cache |
|---|---|---|
| `0x0000_0000` – `0x0000_FFFF` | Program, stack, CPU data (64 KiB) | cached |
| `0x1000_0000` | Test exit (TOHOST, as in the core repo) | bypass |
| `0x2000_0000` – `0x2000_FFFF` | MMIO: NPU, VPU, console | bypass |
| `0x4000_0000` – `0x7FFF_FFFF` | Weights, tokenizer, KV cache, activation buffers shared with the NPU and VPU | bypass |

The core's reset PC is 0. The memory behind both cached and shared ranges is
the same DDR; only the CPU's view differs.

The cached range is fixed by the core: both caches treat `addr < RAM_BYTES`
(64 KiB, a `core_pkg` constant) as cacheable, and changing it would change
the core. 64 KiB holds the code and stack; everything large is in the shared
range.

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
   SoC (behind AXI bridges, with a memory model)
2. Python reference: download stories15M, quantize, fixed-point forward pass,
   small random model
3. CPU-only inference in C on the core (small model): the baseline
4. MMIO, uncached router, ordering rules
5. NPU: split-K matvec, DMA, unit tests; matmuls offloaded (matmul mode
   last, if time)
6. VPU: operations, DMA, unit tests; element-wise steps offloaded
7. Full system in simulation: small model bit-exact, then stories15M; cycles
   per token for the three configurations
8. AWS F2: core clock in Vivado, shell wrapper (XSIM), host program, build
   on a non-F2 instance, run, tokens per second
9. Results and write-up

## Open questions

- **SoC clock**: the core's critical path is long (150 gate levels in
  Yosys); its FPGA clock is unknown until Vivado reports it.
- **DDR bandwidth**: 64 B per cycle is the port's width; what DDR4 actually
  sustains at the SoC clock is measured in step 8.
- **Simulation speed**: the core alone runs about 0.9M cycles/s in Verilator
  with caches (measured), and its commit trace is about 60 bytes per cycle.
  A stories15M token is about 240K NPU cycles plus CPU work; a CPU-only token
  is about 75M+ cycles (an int8 dot product takes about 10 instructions per
  MAC), minutes per token. Long runs turn the trace off and use the small
  model.
