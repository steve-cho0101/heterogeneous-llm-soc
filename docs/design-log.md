# Design log

Decisions as they were made: problem, options, choice, result.

## Step 1: the core behind AXI

### Bus shape

- **Problem**: the core and caches speak their own request/response ports;
  the F2 DDR port and later the NPU/VPU DMAs are AXI4.
- **Choice**: one AXI type for every port, 512-bit data (the DDR port's
  width), single-beat transfers, AW and W accepted together. Narrow transfers
  use their address's byte lanes, as AXI requires. Bursts come with the NPU
  DMA (step 5); the shell boundary will need AW and W split (step 8).

### Reads wait for writes (both bridges)

- **Problem**: the core's port has no write acknowledgement, and AXI does not
  order a read behind an earlier write. Two cases:
  - uncached: the LSQ counts a store as done once accepted, so a later load
    of the same address can reach memory first
  - D-cache: a dirty line is written back on eviction and may be missed
    again soon after
- **Options**: compare addresses against outstanding writes; or hold every
  read until all writes are acknowledged.
- **Choice**: hold every read (`writes == 0`). Simplest; the cost is only on
  reads that follow writes closely.
- **Result**: removing either hold fails a test (`uncached`, `evict`, with
  `JITTER=40 WR_DELAY=100`); with both, every test passes.

### Memory model

- **Choice**: `tb/axi_mem.sv` is sparse (any address), one R and one B per
  cycle, latency `MEM_LATENCY` + random `0..JITTER`, writes `WR_DELAY`
  later still (DDR controllers serve reads ahead of buffered writes). A write
  takes effect when its B goes out and a read takes its data when its R goes
  out, so an ordering bug reads stale data instead of passing by luck.
- **Result**: with jitter alone, the D-cache hold could be removed without any
  test failing; `WR_DELAY` was needed to expose it.

### Answer merge

- **Problem**: the core's response port has no ready; D-cache and uncached
  answers can arrive in the same cycle.
- **Choice**: D-cache answers pass straight through; uncached answers wait in
  an 8-entry queue (8 = load-queue slots, the most reads outstanding, so it
  cannot overflow). Costs uncached loads one cycle.

### Reference model

- **Problem**: `core/scripts/iss.py` models only 64 KiB.
- **Choice**: `scripts/iss_soc.py` subclasses it with a sparse memory above
  64 KiB, matching `axi_mem`. The core stays unchanged.

### Tests that test what they claim

- The first `evict` test never reached the cache: its reloads were forwarded
  from the store queue. Fixed by writing every line first, so the stores
  drain before the evicting loads.
- A stale simulator binary briefly made a passing design look failing: make
  3.81 (macOS) compares whole-second timestamps, and a file restored in the
  same second as a build was not rebuilt. The sim directory name now includes
  a hash of the RTL contents.

## Step 2: Python reference

### The float model first

- **Problem**: the fixed-point model is judged against the float model, so
  the float model has to be right.
- **Choice**: `ref/float_model.py` and `ref/tokenizer.py` follow llama2.c's
  `run.c` (pinned commit) line by line; `make ref-float-check` compiles
  `run.c` and compares the generated text.
- **Result**: same text, 100 tokens, 3 prompts.

### Scales as normalized pairs

- **Problem**: every rescale is a real number; the hardware has none.
- **Options**: a multiplier with a fixed shift per command (loses precision
  when scales vary); a combined per-row scale (recomputed every token); a
  normalized pair (M, e), M in [2^30, 2^31), like a float without exponent
  bias.
- **Choice**: pairs. Products renormalize with one multiply and a compare
  (`pair_mul`); quantize builds its scale from the vector's max exactly
  (`pair_from_int`) times a constant 1/127.

### Square root and division: exact, not tables

- **Problem**: RMSNorm needs 1/sqrt, softmax and quantize need 1/x, once per
  vector.
- **Options**: tables with interpolation (spec); exact integer isqrt and
  division.
- **Choice**: exact. One scalar per vector, so a sequential unit costs a few
  dozen cycles per vector; exact results are easier to match and more
  accurate. Tables stay for the per-element functions (exp, sigmoid).

### RMSNorm precision

- **Problem**: the first version took the square root in Q16.16. For a small
  rms (about 0.003) that leaves 8 significant bits; the op test failed.
- **Choice**: normalize the mean square by an even shift before the square
  root, so the root has 30 bits; undo the shift after.
- **Result**: op error within 4 LSB at every scale tested; argmax agreement
  97.0% -> 97.5%.

### One activation scale per vector

- **Problem**: is int8 accuracy good enough, and what limits it?
- **Measured** (int8 rounding simulated in float, one point at a time,
  4 prompts x 120 tokens; argmax agreement / logit error):

  | Rounded to int8 | Agree | Error |
  |---|---|---|
  | weights | 98.9% | 1.95% |
  | activations, per vector | 97.3% | 2.59% |
  | activations, per 32 | 98.6% | 1.10% |
  | KV cache | 99.3% | 0.46% |
  | q per head | 99.5% | 0.26% |
  | probabilities | 99.5% | 0.58% |
  | all (the fixed model's formats) | 97.3% | 3.27% |
  | all, activations per 32 | 98.4% | 2.40% |

  The integer model: 97.0% / 3.43% (97.5% / 3.57% after the RMSNorm fix),
  so the integer arithmetic adds almost nothing beyond the formats.
- **Choice**: keep one scale per vector. Groups of 32 would put a multiply
  per group into the NPU's adder tree for about 1 point, and weights would
  then dominate. Text stays fluent; greedy runs eventually differ, as any
  change of arithmetic does.

### Golden values

- **Choice**: tests pin the fixed model's tokens and a hash of every logit,
  for the small model (random 32-token prompt) and stories15M. A change to
  any op changes the hash; the hardware must reproduce it.
- The small model alone repeats one token after a few steps, so its golden
  run uses a random prompt to cover varied inputs.

## Step 3: CPU-only inference in C

### One program, any model

- **Problem**: the C program needs the quantized model, and should not be
  rebuilt per model or prompt.
- **Choice**: `ref/export.py` writes a model image (header of offsets, then
  the tensors, LUTs and the prompt), loaded at `0x4000_0000`. The program
  reads the header, so one binary runs the small model and stories15M. The
  KV cache and logits go in the scratch area after the image, laid out as
  the NPU will read them (K rows per position, V transposed).

### Check the C natively first

- **Problem**: debugging a bit mismatch in a 10M-cycle simulation is slow.
- **Choice**: the same C files build natively (`sw/llm/host.c`). Each op is
  tested against `ref/fixed_ops.py` through ctypes on random and extreme
  inputs (`tests/test_c_ops.py`); whole runs compare tokens and a hash of
  every logit (`tests/test_llm_host.py`). Only then the SoC run.
- **Result**: C matched Python on the first native run, and the SoC matched
  on its first run.

### Console and timing before MMIO

- **Choice**: until the MMIO block (step 4), the testbench watches AXI
  writes: `0x2000_0000` prints a byte, `0x2000_0004` prints a marker with
  the cycle count. The core has no cycle CSR; markers time each position.

### Baseline: limited by uncached weight loads

- **Measured** (small model, 8 positions, cycles per token):

  | Memory latency | Cycles per token | IPC |
  |---|---|---|
  | 1 | 647K | 1.63 |
  | 30 | 1.23M | 0.86 |
  | 100 | 2.82M | 0.37 |

- The inner loop is 23 instructions per 4 MACs (one uncached word load).
  The 32-entry ROB holds about 1.4 iterations, so about one weight load is
  in flight: memory latency, not instructions, sets the speed beyond a few
  cycles of latency. Weights cannot be cached (64 KiB cacheable, step 1).
- **stories15M** (2 positions, latency 30): 99.8M cycles per token, IPC
  0.94, 6.6 cycles per MAC (longer rows than the small model's). About
  200M cycles in 2 minutes of simulation. At 100 MHz that would be about
  1 token per second: the number the NPU and VPU are measured against.

## Step 4: MMIO, uncached decode, ordering rules

### A copy engine before the NPU

- **Problem**: the command interface and ordering rules need a unit that
  writes memory and counts completions, and the NPU is step 5.
- **Choice**: a small DMA (`rtl/copy_engine.sv`, 1 command: copy) behind
  the same front as the NPU and VPU will use (`rtl/cmd_queue.sv`: FIFO,
  wait field, DONE/ACCEPTED/STATUS). It is an AXI master of its own.
- **Result**: the rules are tested end to end now; step 5 only adds an
  engine behind the queue.

### Decode after the uncached bridge

- **Choice**: `rtl/uc_demux.sv` splits the uncached AXI stream: MMIO block,
  memory (shared range) or an error responder (reads 0, writes dropped).
  The memory model never sees MMIO addresses; the testbench reads console
  and marker from SoC ports instead of watching the bus.
- **MMIO writes wait** in `word_axi` until every earlier write is
  acknowledged (one extra condition on AW valid).

### Rules that need a test that fails without them

| Rule | Removed how | Result without | With |
|---|---|---|---|
| MMIO write waits for earlier writes | condition dropped in `word_axi` | `copy` and `order` fail (WR_DELAY 100) | pass |
| DONE only after the engine's writes are acknowledged | DONE when sent | both fail, 64/64 stale | pass |
| Result read depends on the count | plain read after the loop | 60/64 stale (TAGE, MMIO_LAT 60) | 0/64 |

- `copy` writes its source high to low, so the last write is the first beat
  read: written low to high, it passed even without the write rule.
- Stale reads without the dependency depend on timing: 60/64 with TAGE and
  60-cycle MMIO reads, 32/64 at memory latency 1 with WIDTH=1, 0 with the
  default 2-cycle MMIO reads. The dependent read was never stale.

### Found: a spin loop can starve its own doorbell

- **Problem**: the copy test hung in its second round. The last two command
  words never left the core: the LSQ sends a committed store only when no
  load is ready to issue or the store queue is full
  (`core/rtl/memory/lsq.sv`). Once TAGE predicts the poll loop taken, the
  next iterations' loads are always ready.
- **Options**: change the core (not allowed); stall loads in the router
  (doesn't help: the LSQ picks the load before looking at ready); chain the
  polls.
- **Choice**: each poll's address depends on the previous count
  (`soc_wait`): one poll in flight, and stores drain while it is out.
- **Result**: copy, order and all configurations pass.

### Found: store-to-load forwarding for any address

- The LSQ forwards a store's data to a younger load of the same address
  whatever the address: a register read right after a write to it returns
  the written value without reaching the bus. Rule: software never reads
  back a register it just wrote (the registers are write-only or read-only).
