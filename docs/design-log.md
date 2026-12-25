# Design log

Decisions as they were made: problem, options, choice, result.

## Step 1: the core behind AXI

### Bus shape

- **Problem**: the core and caches speak their own request/response ports;
  a DDR port and later the NPU/VPU DMAs are AXI4.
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

- **Choice**: `tb/axi_mem.sv`: sparse, latency `MEM_LATENCY` + random
  `0..JITTER`, writes `WR_DELAY` later still. Writes take effect at their B,
  reads take data at their R, so an ordering bug reads stale data instead of
  passing by luck.
- **Result**: with jitter alone, the D-cache hold could be removed without any
  test failing; `WR_DELAY` was needed to expose it.

### Reference model

- `scripts/iss_soc.py` extends the core's ISS (64 KiB only) with a sparse
  memory above 64 KiB, matching `axi_mem`.

### Tests that test what they claim

- The first `evict` test never reached the cache: its reloads were forwarded
  from the store queue. Fixed by writing every line first.
- make 3.81 compares whole-second timestamps, so a stale simulator once made
  a passing design fail; the sim directory name now hashes the RTL.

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

- Tests pin the fixed model's tokens and a hash of every logit (small model
  with a random 32-token prompt, since it repeats one token otherwise; and
  stories15M). The hardware must reproduce the hash.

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
  0.94, 6.6 cycles per MAC: the baseline the NPU and VPU are measured
  against.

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

- `copy` writes high to low so the last write is the first beat read;
  written low to high, it passed even without the write rule.
- Stale reads depend on timing (60/64 with slow MMIO, 0 with the default);
  the dependent read was never stale.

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

## Step 5: NPU (split-K matvec)

### Array and data order

- **Problem**: split-K matvec at 64 MACs per cycle (one 64-byte beat) on an
  output-stationary array. Splitting K into contiguous quarters needs four
  scattered reads per step; memory gives whole beats of one row.
- **Choice**: 16 output rows per group, one column each. A step loads one
  beat (row j, tile b) into column j's shift register; array row i takes
  bytes 16i..16i+15 of every tile (K split interleaved per tile). Input
  bytes enter at column 0 and move one column per step, meeting each
  column's bytes in time. A column's 4 sums are added the step after its
  next group starts: one output per step, so one rescale pipeline.
- **Built**: 4 x 16 PEs (the rows split-K uses); matmul mode (16 rows) is
  still optional.

### Alignment instead of a realign unit

- **Problem**: rows of 288 bytes and K heads of 48 bytes are not beat
  aligned.
- **Options**: realign unaligned rows in hardware; pad in memory.
- **Choice**: pad (image format LLM2). A 288-byte row takes 5 beats either
  way; a 48-byte head row padded to 64 takes 1 beat instead of 1-2. The NPU
  ignores bytes past `cols`. (Packing rows would save 9% of weight beats:
  step 7.)

### Memory model queue

- **Found**: 288x288 took 3011 cycles for 1457 steps; reads were accepted
  every other cycle. `axi_mem` held 16 reads, and at latency 30 that caps a
  master at 16/30 beats per cycle.
- **Choice**: `MEM_QUEUE` knob, default 64 (a pipelined DDR path). 288x288:
  53 MACs per cycle (57.6 is the limit with padded rows). Whether a real DDR
  controller keeps that many reads in flight is unknown.

### Tests

- `sw/soc_tests/npu.c`: 10 shapes (odd sizes, scales, saturation, garbage
  past `cols`), queued commands, x from the copy engine, a bad command;
  against `op_matvec` in C. Pass in five memory/core configurations.
- **Found**: a bad command never completed (DONE stuck): it now completes.
- Removing the NPU's wait on the copy engine fails the test (with a copy
  slow enough to lose the race).

### Found: the default prompts were wrong

- `$(if ...,1,483,321,351,Once upon a time)` splits at every comma: the
  small model ran prompt `1`, stories15M the text `483`. Outputs matched
  anyway (expected files come from the same prompt). Fixed, and the image
  name now has the prompt's hash so a new prompt rebuilds it.

### Results (latency 30, cycles per token, output matches the reference)

| Model | CPU only | NPU | NPU busy |
|---|---|---|---|
| small (8 positions) | 1.24M | 356K | 5.3K (1.5%) |
| stories15M (8 positions; CPU only: 2) | 100.0M | 5.14M | 280K (5.5%) |

- stories15M: "Once upon a time, there was a", 19.5x CPU only. The logit
  hash (a check) is 1.34M of the 5.14M; most of the rest is the CPU's
  element-wise ops (step 6).

## Step 6: VPU

### Measure first

- `LLM_PROF=1` (NPU build) times each kind of CPU work with the cycle
  counter. stories15M, cycles per token (5.26M total, +2% for the timing):

  | quantize | logit hash | silu_mul | rmsnorm | NPU matvec | rope | add | argmax | rest |
  |---|---|---|---|---|---|---|---|---|
  | 1.49M | 1.34M | 0.83M | 0.50M | 0.30M | 0.25M | 0.24M | 0.16M | 0.15M |

- The hash is a check (FNV-1a of every logit): it stays on the CPU, timed
  apart by a marker; results are given without it.

### Load, compute, store

- **Choice**: each command loads its operands (DMA, realigned to byte 0 of
  a 4 KiB buffer, so inputs need no alignment), makes passes 16 lanes per
  cycle, then stores. One-per-vector or per-group values (64-bit divide,
  square root) go through a sequential scalar unit: 64 and up to 32 cycles,
  once per vector. Argmax streams 1024-element chunks.
- **Quantize with groups and strides**: one command does all heads of K
  (padded rows), V^T (one byte per row: strided byte writes) or q, with a
  scale pair per group written where the KV scale arrays expect it.
- **Not done**: overlapping load, compute and store. (The buffers were byte
  arrays with 64 ports: fixed in step 11.)

### Units order themselves (wait field)

- Each VPU command waits for every NPU command issued before it, and the
  reverse. The CPU waits only to read a value: a quantize scale (the next
  matvec's command words carry it) or the token.
- Rule removed: VPU commands not waiting on the NPU: output mismatches.
  NPU commands not waiting on the VPU: still matches, because every matvec
  already follows a CPU wait (for its scale). Kept: it costs nothing.

### Tests

- `sw/soc_tests/vpu.c`: all 9 commands against the C ops (bit-exact with
  Python), lengths 1, 2, 15, 16, 17, 48, 64, 288, 768, 1024, inputs at odd
  addresses, every magnitude, ties, the three quantize layouts, argmax over
  5000, a bad command; 127 commands.
- **Found**: softmax wrong for negative inputs: LUT entries are uint32 in C
  and the exp2 LUT's last entry is 2^31; the RTL sign-extended it. Fixed
  (both LUTs zero-extended).

### Results (latency 30, cycles per token without the hash, outputs match)

| Model | CPU only | + NPU | + NPU + VPU | NPU busy |
|---|---|---|---|---|
| small | 1.21M | 336K | 18.3K | 5.4K |
| stories15M | 98.9M | 3.97M | 335K | 281K (84%) |

- stories15M: 295x CPU only, 11.8x the NPU alone; the NPU is 84% of a
  token.

## Step 7: full system, where the time goes

### Measure first

- Testbench counters per token (model time, without the hash): NPU busy,
  VPU busy, both busy, neither busy (CPU only), NPU read beats, and VPU busy
  cycles by opcode and phase.
- stories15M, NPU + VPU, before the changes below (335.0K per token):

| | Cycles |
|---|---|
| NPU busy | 280.7K (270K read beats: the port is 96% busy while it works) |
| VPU busy | 43.8K: divide 13.8K (quantize 11.0K), load 13.2K, write acks 6.5K, passes 5.1K, store 3.4K |
| CPU only | 10.6K: about 67 waits per token to read a quantize scale |
| Both busy | 0: the wait fields serialize the units |

- Floor: 261K weight beats per token as stored. 24K of them are padding
  (288-byte rows padded to 320); 237K without it.

### Divider: start at the quotient's top bit

- **Problem**: the scalar divider takes 64 cycles, one bit each, but
  quantize, softmax and rmsnorm's 1/r have quotients below 2^31.
- **Choice**: start the remainder at num >> 31 and run 31 steps (bounds in
  `ref/fixed_ops.py`'s docstrings). The sum of squares / n keeps 64.
- **Result**: VPU 43.8K -> 36.7K per token.

### Vector scale by address

- **Problem**: a matvec's command words carried its vector scale, so the
  CPU waited for each quantize to read the scale before sending the matvec.
- **Options**: keep the waits; let the VPU write the NPU's queue; let the
  NPU read the scale from memory.
- **Choice**: the NPU reads it (`vm`, `ve` are addresses, word aligned), two
  more beats per command. The quantize writes it, the matvec waits for the
  VPU anyway; the next quantize waits for that matvec, so it can't be
  overwritten early. The CPU waits only for the token.
- **Result**: CPU-only time 10.6K -> 0.8K per token. The NPU's wait on the
  VPU is now required: without it, the output mismatches (step 6: it still
  matched, the CPU wait covered it).

### Not done

- Row padding (24K beats, 9% of weight beats): needs the NPU to realign
  weight rows.
- Overlapping the units: both busy is 0. The chain within a token is mostly
  serial; per-head attention and RoPE could overlap the NPU with finer wait
  counts. The VPU (36.7K) is the rest of the gap.

### Results (`make results`, docs/results.md; latency 30, without the hash)

| Model | CPU only | + NPU | + NPU + VPU | NPU busy |
|---|---|---|---|---|
| small | 1.21M | 308K | 13.3K | 5.4K |
| stories15M | 99.0M | 3.56M | 318K | 281K (88%) |

- stories15M: 311x CPU only (step 6: 295x). Within 22% of the stored
  weight floor (261K beats), 34% of the unpadded one (237K).
- The NPU-only build got faster (3.97M -> 3.56M) with no change to its
  work: a code-layout effect (D-cache misses), not a design result.

## Step 9: write-up

- The README is the write-up: design, results with the time breakdown, the
  ordering rules the out-of-order core needs, verification, what's not done.
- Results stay in cycles. There is no step 8 (dropped).

## Step 10: core changes for the interface

- **Problem**: with the core unchanged, the interface carried workarounds:
  a router splitting its data port, an MMIO-write rule in `word_axi`, result
  reads that depend on DONE (`soc_after`) and chained polls (`soc_wait`).
  The goal was simpler glue and software, not speed (the CPU is 0.8K of
  318K cycles per token).
- **Options**: (a) keep the workarounds; (b) change the core: an uncached
  port, MMIO loads not speculative, a FENCE that waits for write
  acknowledgements; (c) as (b), but every uncached store waits for the last
  one's acknowledgement instead of a FENCE.
- **Choice: (b).** (c) would put a round trip on every command word.
  Details and core tests in `core/docs/design-log.md`:
  - `umem` port for everything above 64 KiB, with `umem_wack` per write
    (`word_axi` passes AXI write responses back).
  - Loads from `0x1000_0000`–`0x3FFF_FFFF` (MMIO, TOHOST) only from the ROB
    head after older stores have left; shared memory is still read
    speculatively.
  - FENCE dispatches alone with the ROB empty, no store waiting and no
    uncached write unacknowledged.
- **SoC side**: `dmem_router` deleted; `word_axi` drops the MMIO-write
  rule. `soc.h`: `soc_dep` and `soc_after` gone, `soc_wait` is a plain loop
  ending in a fence, `soc_fence()` before a command that reads what the CPU
  wrote.

| Block | Before | After |
|---|---|---|
| dmem_router | 682 cells, 9 levels | removed |
| word_axi | 739 cells, 13 levels | 722 cells, 10 levels |
| core lsq (2-wide) | 13,065 cells, 62 levels | 14,614 cells, 79 levels |

  The hardware is about 850 cells larger in all: the split and the ordering
  moved into the core.

### Tests

| Check | Result |
|---|---|
| core: `make test` (with `io_order.S`), 16 unit testbenches, lint | pass, 0 warnings |
| core: random programs with uncached RAM, COUNT, fenced SNAP (`--io`) | 590 pass, six configurations |
| core: I/O-load rule or FENCE rule removed | 20 of 20 random programs fail |
| SoC: `make test`, lint | 9/9 match, 0 warnings |
| SoC: soc-test, small model (NPU and VPU builds), five configurations | pass |
| SoC: fence removed from `soc_wait` (MMIO_LAT 60) | `order` 62/64 stale; model tokens wrong from position 5 |
| `order` without fences | 53/64 (latency 1), 62/64 (MMIO_LAT 60) stale; 0 with |

### Results (`make results`, latency 30)

| Model | CPU only | + NPU | + NPU + VPU |
|---|---|---|---|
| small | 1.21M -> 1.19M | 308K -> 336K | 13.3K -> 13.4K |
| stories15M | 99.0M -> 97.0M | 3.56M -> 3.94M | 318.2K -> 318.3K |

- NPU + VPU: unchanged. Speedup 311x -> 305x, because CPU only got faster.
- CPU only: the binary is identical; the 2% is the router's hop on every
  uncached load (the weights are uncached).
- NPU only: the fence before each matvec costs 1.1K cycles per token; the
  rest of the change is code layout (as in step 7).

## Step 11: VPU buffers as SRAM, shared multipliers

- **Problem**: the VPU could not be synthesized. Its four buffers were byte
  arrays read and written at any byte by every lane in the same cycle (64
  write ports, 64-160 read ports each), so Yosys built them from flip-flops
  and muxes; at MAX_N 64 the front end took 40 minutes, FSM extraction then
  ran 3 hours, and ABC did not finish in 15. It passed every simulation:
  Verilator does not care about ports.
- **Options**: (a) keep it, report "not synthesizable"; (b) SRAMs with one
  read and one write port, 64-byte rows, and realignment where an access
  is not row-aligned; (c) as (b), but banks of 32-bit words.
- **Choice: (b).** Every access already moves 64 bytes per cycle; rows
  match the AXI beat. `rtl/sram.sv`: one write port (byte enables), one
  read port, data the cycle after.

| Access | Before | Now |
|---|---|---|
| Load (DMA) | 64 byte writes at any offset | each beat rotated against the one before, one row written; a stream's last row the next cycle |
| Pass | 16 lanes read any word, same cycle | one row read, computed the next cycle (pipelined, a row per cycle) |
| LUT (exp, SiLU) | 32 reads at any word per cycle | `LUT_PORTS` (4) lookups per cycle: C has one copy per port, in even and odd rows, so words idx and idx + 1 are one read of each bank |
| Quantize output | byte j of the group at any offset | byte i of the vector (byte enables); the store realigns by the group's start |
| Store | 64 bytes at any row offset | one row read, written the next cycle |

- **Shared multipliers**: with the buffers fixed, ABC still did not finish
  in an hour: each op had its own 16 lanes of multipliers (161 multiplier
  cells, 917K gates into ABC). Now each lane has two 33 x 33 multipliers
  that every op shares (one op runs at a time); LUT port p borrows lanes p,
  p + 4 and p + 8. 352K gates into ABC.
- **Found along the way**:
  - The 3-hour FSM extraction was `qb` (quantize bit length), not the
    buffers: Yosys took it for a 65-state machine; `fsm_encoding = "none"`.
  - ABC's default script (`fraig`, `scorr`: SAT sweeping) is very slow on
    multipliers; the VPU's area pass uses `strash; dc2; map` (on the NPU:
    8% more cells than the default, 157,625 vs 145,426).
  - SOFTMAX did not check that its LUT fits a buffer (exp2_bits up to 16
    would have wrapped); `cmd_ok` rejects it now.

### Synthesis (MAX_N 64; `scripts/synth.py --only vpu`, about 15 minutes alone)

| | Before | Now |
|---|---|---|
| Buffers | flip-flops and muxes | 28,544 SRAM bits, every array one read and one write port |
| Cells | did not finish | 524K (light ABC script: about 480K comparable), 7K flip-flops |
| Longest path | did not finish | 359 levels |

- The VPU is the largest block (core 205K, NPU 145K): the 16 lanes' 64-bit
  shifts, saturation and multipliers, not the buffers, which are SRAM.
- The longest path was argmax's 16-lane serial compare: a tree in step 12.

### Tests

| Check | Result |
|---|---|
| lint | 0 warnings |
| soc-test (VPU: 127 commands, odd alignments), five configurations | pass |
| small model, NPU and VPU builds, five configurations | outputs match |
| stories15M, NPU + VPU | output matches |

### Results (latency 30, cycles per token without the hash)

| | Before | Now |
|---|---|---|
| stories15M, NPU + VPU | 318.3K | 320.7K |
| VPU busy | 36.7K | 39.1K |
| small, NPU + VPU | 13.4K | 13.8K |

- SiLU's LUT pass: 5 cycles per row instead of 1 (4 lookups per cycle):
  +1.2K. 16 ports would make it 2 cycles per row, with 16 copies of C.
- The rest, +1.3K: a cycle per pass, store and load (the SRAM read, the
  last row) and softmax's exp (also a LUT pass).
- Sharing the multipliers changed no cycle count (same 320,669).

## Step 12: OpenROAD (Nangate45), VPU pipelined to the core's clock

- **Problem**: all results were in cycles; the clock was unknown. Yosys
  gate levels (core 153, VPU 359) do not give a frequency.
- **Choice**: OpenROAD-flow-scripts on Nangate45 (open 45 nm library;
  `scripts/orfs/`): each block synthesized and timed, the core placed and
  routed. Typical corner, SRAMs as flip-flops. The goal is the clock, not
  physical design.

### Before pipelining (synthesis, typical corner)

| Block | Area (µm²) | Min period | fmax | Longest path |
|---|---:|---:|---:|---|
| core_top | 454K | 7.34 ns | 136 MHz | CDB arbiter -> LSQ |
| npu | 625K | 3.45 ns | 290 MHz | shift -> product register |
| vpu (MAX_N 64) | 804K | 15.24 ns | 66 MHz | buffer read -> QMAX serial max -> divider start |

### VPU pipelining

- **Why it was slow**: the multipliers are shared, so static timing sees
  every op's worst input mux, product and result logic in one path, even
  though one op runs at a time. Chains: NORM and SiLU multiplied two or
  three times per cycle; pass ends fed the last row's sums straight into
  the divider; MAX/QMAX were 16-lane serial chains; LUT lane indices were
  32-bit arithmetic on the step counter (`(lstep - k) * LP + p`).
- **Options**: (a) leave it, SoC clock set by the VPU; (b) a separate VPU
  clock (a second clock domain, CDC on every port); (c) pipeline the VPU.
- **Choice: (c)**, in two rounds:

| | Round 1 | Round 2 |
|---|---|---|
| Change | a register between chained products (NORM, LUT finish in 3 stages); pass ends a cycle later, from registered sums; max trees | every product registered (passes: multiply, then finish and write); LUT groups and lane-valid masks as registers; LUT row written from `yrow` |
| Min period | 9.62 ns (104 MHz) | **7.32 ns (137 MHz)** |
| Area | 804K µm² | 832K µm² (flip-flops 18% -> 19%) |
| stories15M cycles/token | 322.1K | 322.6K |

- Costs: NORM reads a row every other cycle (its second product reuses the
  product registers); a LUT row takes 7 steps instead of 5; each pass ends
  2 cycles later. +1.9K cycles per token (+0.6%), VPU busy 39.1K -> 41.1K.
- ADD and MULSC reuse the product registers for their sum and shift.
- The VPU's longest paths are now the SS sum, SiLU's x * sigmoid and
  NORM's second product (7.3 ns), level with the core.
- Area caveat: `MAX_N 64` keeps synthesis short; its 28.5 Kbit of buffers
  are flip-flops (about 0.13 mm²). Full size (`MAX_N 1024`, about 300 Kbit)
  would be about 1.4 mm² as flip-flops; with SRAM macros the VPU would be
  about 0.9 mm² (estimate). The NPU's 35 Kbit are flip-flops too (about
  0.45 mm² with macros).

### Core place and route (CLOCK_PERIOD 7.5, 40% utilization)

| | |
|---|---|
| Achieved | 7.65 ns, **130.8 MHz** (42 paths miss 7.5 ns by up to 0.15 ns) |
| Standard cells | 0.456 mm² (die 1.14 mm²) |
| Power | 70 mW (default activity) |
| Checks | 0 routing DRC errors, 0 hold violations, 68 max-capacitance warnings |

- Layout cost about 4% (136 -> 131 MHz).

### Tests

| Check | Result |
|---|---|
| lint | 0 warnings |
| soc-test, small model (VPU build), five configurations | pass, outputs match |
| stories15M, NPU + VPU | output matches |

### Result

- One SoC clock, set by the core: 130.8 MHz / 322.6K cycles = **about 405
  tokens per second** (stories15M, memory latency 30 cycles).
- Without pipelining the VPU would have set it: about 66 MHz, 205 tokens/s.

## Step 13: no logits for known prompt tokens

- **Problem**: the prompt ran like generation: logits after every token,
  though the next prompt token is already known. The classifier is 160K of a
  token's 261K weight beats.
- **Choice**: only the last prompt token and the generated ones compute
  logits (`classify` split from `forward`). No hardware change; first half
  of faster prefill, and the baseline for matmul mode.
- **Checking**: the logit hash no longer covers prompt positions, so an
  image flag (`LLM_ALL=1`) still computes them all. Wrong prefill also shows
  in later logits, through the KV cache.
- **Reports**: prefill and decode apart; `LLM_BENCH=1` is a 64-token prompt.
  Averages before this step mixed both kinds of position (same work then).

| stories15M, 64-token prompt, NPU + VPU | Before | Now |
|---|---:|---:|
| Prefill, cycles per token | 324.5K | **154.4K** (2.1x) |
| ... NPU busy / VPU busy | | 117.5K / 36.6K |
| Prompt to the first new token | 20.8M (159 ms) | 10.1M (77 ms) |

- Times at the core's 130.8 MHz. Decode is unchanged.
- Tests: outputs match, with and without prompt logits, on the host and the
  SoC; small model (NPU, VPU, 64-token prompt) and soc-test in five
  configurations.

## Step 14: matmul mode

- **Problem**: a prompt token was 117.5K NPU cycles, bound by memory: each
  weight byte read for one token. Prompt tokens are all known, so several can
  share each byte.

| Option | Peak | Tokens to fill it | Input buffers | Control |
|---|---|---:|---:|---|
| 16 x 16, one token per array row, 16 B of weights per step | 256 MACs/cycle | 16 | 16 | a second dataflow |
| **4 banks of the 4 x 16 split-K array, one token per bank, 64 B per step** | same | **4** | **4** | the same walk |

- **Choice**: banks. Short prompts gain too. It reads 4 times the weight bytes
  of the first option, on a port nothing else needs meanwhile.
- **Command**: MATMUL, MATVEC's words plus a vector count and x, y strides.
  Weight registers, walk and row scales shared; per bank: x, sums, vector
  scale, rescale, output beat. Unused banks hold still.
- **Software** (NPU + VPU build): `forward` takes up to 4 tokens and finishes a
  layer for all before the next. The K and V cache matvecs are shared too:
  scores past a token's own position are ignored, and its probabilities there
  are zero.
- **Found**: decode of the small model got 20% slower at first. The batched
  `forward` no longer fit the 4 KiB direct-mapped I-cache, and the units waited
  for commands. Now one function built for size, helpers out of line.

| stories15M, NPU + VPU | Step 13 | Step 14 |
|---|---:|---:|
| Prefill, cycles per token (64-token prompt) | 154.4K | **67.1K** (2.3x) |
| ... NPU busy / VPU busy | 117.5K / 36.6K | 30.3K / 36.5K |
| Prompt to the first new token | 10.1M (77 ms) | 4.55M (35 ms) |
| Decode, cycles per token | 322.4K | 322.8K |
| NPU area, clock (Nangate45, synthesis) | 0.625 mm², 290 MHz | 1.213 mm², 261 MHz |

- Cost: the NPU doubles in area, for the prompt only. The core still sets the
  clock (131 MHz).
- The VPU is now the larger part of a prompt token.
- Tests: MATMUL with 1 to 4 vectors on 10 shapes against `op_matvec`; outputs
  match with logits checked at every prompt position; small model and soc-test
  in five stress configurations. The soc-tests now run in parallel.

## Step 15: 4-bit weights (rejected)

- **Problem**: generation is bound by weight reads: 261K beats of 64 bytes per
  token. 4-bit weights would cut them.
- **Measured before any RTL**: 4-bit weights in the fixed-point model
  (activations unchanged), fed the float model's text; 8 prompts x 150
  positions, greedy and sampled. Agree: same argmax as float, greedy text.
  Perplexity: sampled text, float 3.64.

| Layers | Classifier and embedding | Agree | Perplexity | Weight beats per token |
|---|---|---:|---:|---:|
| **8-bit** | **8-bit** | **96.7%** | **3.64** | **261K** |
| 4-bit, scale per row | 8-bit | 80.4% | 4.65 | 219K |
| 4-bit, best | 8-bit | 88.2% | 3.86 | 220K |
| 8-bit | 4-bit, best | 92.3% | 3.83 | 197K |
| 4-bit, best | 4-bit, best | 86.2% | 4.01 | 156K |

- Best: one scale per 32 weights, and GPTQ (later weights in a row make up for
  each rounding error), calibrated on separate text sampled from the float
  model.
- **Choice**: stay at 8-bit. A different token 1 time in 7 instead of 1 in 30
  is too much for about 1.5x (estimate from the beats; not 2x, since 288
  4-bit weights still take 3 beats against 5). Scales per group would also need
  new NPU hardware.
- Not tried: retraining the model for 4-bit weights.

## Step 16: energy per token

- **Problem**: speed, clock and area were known, energy was not. The core's
  70 mW came from default activity, not from a program.

| Option | Activity comes from | |
|---|---|---|
| Default activity | a guess for every net | same answer for busy and idle |
| RTL toggles on registers | simulation; the tool guesses the logic between | weak on multipliers |
| **Replay on the gate-level netlist** | every net counted | needs a gate-level simulator that is fast enough |

- **Choice**: replay. The RTL run records each block's ports; a small
  event-driven simulator (`scripts/power/gatesim.cpp`) runs the netlist on them.
  It also checks the netlists: outputs equal the RTL's in all 601K cycles after
  reset, for the core, NPU and VPU.
- **VPU**: synthesized again at full size, its buffers as SRAM black boxes. The
  `MAX_N 64` version cannot run stories15M's vectors.
- **Layout**: only the core has one. The NPU and VPU get its clock tree power
  per flip-flop and its wire factor (1.70x switching).

| stories15M, one generated token | CPU only | NPU + VPU |
|---|---:|---:|
| On chip | 51.3 mJ | **0.75 mJ** (69x less) |
| DRAM, 10 to 20 pJ/bit | 1.3 to 2.6 mJ | 1.4 to 2.9 mJ |
| Average power on chip | 69 mW | 303 mW |

- **Found**: clocks dominate. An idle NPU uses 77% of its busy power, the VPU
  92%; the core 61 mW waiting against 68 mW working. In generation 42% of the
  NPU's flip-flops never change (mostly the three unused banks).
- Clock gates on idle units and unused banks: about 0.75 -> 0.53 mJ at best
  (estimate, not built).
- With DRAM the gain is 15x to 24x: both versions read the same weights.
- Not counted: glitches, the bus, the caches' logic, SRAM leakage.

## Step 17: clock gating

- **Problem**: step 16 showed clocks dominating: an idle NPU used 77% of its
  busy power, and 42% of its flip-flops never changed in generation.

| Option | Covers | |
|---|---|---|
| Gates in the RTL for idle units and unused banks | about 30% of on-chip energy (estimate) | a wake-up bug can lose a command |
| **Gates from synthesis** (Yosys `clockgate`, groups of 8 or more) | every register with an enable, each buffer row on its own | no RTL change |

- **Choice**: synthesis. The RTL already says when each register loads.
- **Checking**: `gatesim` handles gated clocks. Outputs equal the RTL's in the
  model run and in the units' whole test suites (bad commands, odd shapes, all ops).

| | No gates | Gated |
|---|---:|---:|
| On chip, per generated token | 748 µJ | **383 µJ** (134x less than CPU only) |
| ... with DRAM | 2.2 to 3.6 mJ | 1.8 to 3.3 mJ |
| NPU busy / idle | 208 / 161 mW | 85 / 19 mW |
| VPU busy / idle | 41 / 38 mW | 21 / 16 mW |
| NPU area, clock | 1.213 mm², 261 MHz | 1.014 mm², 275 MHz |
| VPU area without SRAMs, clock (full size) | 0.693 mm², 126 MHz | 0.653 mm², 132 MHz |

- Smaller and faster too: a gate replaces a row of muxes that held the old value.
- 310 gates in the NPU, 176 in the VPU; 291 and 246 flip-flops stay ungated.
- **Correction**: step 12's 137 MHz was the VPU with 64-element buffers. At full
  size it reached 126 MHz, below the core, so the clock would have been 126 MHz
  (about 389 tokens/s). Gated it is 132 MHz, and the core sets the clock again.
  Paths through the SRAMs are not timed.
- Left: the core (not gated) is now 39% of the on-chip energy; idle units are
  mostly leakage.

## Step 18: overlapping the units

- **Problem**: the NPU and VPU never ran at the same time (step 7). A prompt
  token is 30K cycles of NPU and 36K of VPU, one after the other.
- **Measured first**: every command of a real run (64-token prompt) was traced,
  and its true dependencies taken from the addresses it reads and writes. A
  timing model (CPU issue time, 64-word queues, shared read port) replays them
  in other orders. It gives today's order within 0.2% of the simulation.

| Model, stories15M, 64-token prompt | Prompt token | First generated token |
|---|---:|---:|
| As it was | 67.1K | 326.6K |
| **Attention heads overlap** | 64.0K (1.05x) | 314.3K (1.04x) |
| Two prompt batches, staggered | 53.3K (1.26x) | no change |
| ... if issuing a command takes twice as long | 59.0K (1.14x) | |

- **Choice**: heads only. Two batches missed the bar set beforehand (1.3x): both
  often need the same unit, so they overlap a third of the time. It would
  also cost a second set of buffers and code in a full 4 KiB I-cache.
- **What changed** (`sw/llm/model.c`, no RTL): the NPU scores head h + 1 while the VPU
  works on head h, and RoPE starts before Wk and Wv finish. VPU commands wait
  for all NPU commands but the last `npu_ahead`. `s` and `p8` have two copies,
  in space each vector already had.

| Simulation, stories15M | Before | After |
|---|---:|---:|
| Generated token, short prompt | 322.8K | **314.5K** (-2.6%) |
| ... after a 64-token prompt | 329.6K | 319.6K (-3.0%) |
| Prompt token (64-token prompt) | 67.1K | **64.7K** (-3.6%) |
| Prompt to the first new token | 4.55M | 4.39M (34 ms) |
| Both units busy, generated token | 0 | 10.1K |

- The model was a little optimistic (4% and 5% predicted, 3% and 4% measured).
- About 416 tokens per second at 131 MHz (was 405); on chip 383 -> 378 µJ per
  generated token (136x less than CPU only).
- `make demo` (`scripts/demo.py`): type a prompt, the simulated SoC writes the story
  live. Its build leaves out the logit hash; tokens are checked afterwards.
- Tests: tokens and logit hashes equal the reference (both models, all logits,
  five stress configurations). Waiting for one NPU command too few, or
  one copy instead of two, gives wrong tokens.

## Step 19: a chat model, in the reference

- **Goal**: a real chat model on the same hardware. SmolLM2-135M-Instruct is the
  same kind of model (Llama layers, tied embeddings), 9x the weights.
- **Checked before any C or RTL**: does it survive int8? 12 questions and two
  texts, about 1,100 tokens:

| | Float | Fixed point |
|---|---:|---:|
| Perplexity, neutral text | 16.26 | 17.15 (+5.5%) |
| Next token right, neutral text | 46.6% | 46.1% |
| Same argmax as float, answers / text | | 92.4% / 86.7% |

- Answers read about as well as float's. Largest activation 25.7K of Q16.16's 32.8K;
  nothing saturates.

| New in the model | How |
|---|---|
| 9 query heads share 3 K/V heads | the cache holds 3; head h reads `kv_head(h)` |
| FFN vectors of 1536, over the units' 1024 | W2 in two column blocks, a scale each, products added |
| RoPE rotates (j, j + 32), base 100,000 | rows of Wq and Wk reordered offline; new table |
| Byte-level BPE, chat format | `BpeTokenizer`, `ref/chat.py` |

- No op changed, so no RTL change is expected.
- **Checked against the official libraries**: logits within 0.0002 (float), the chat
  format, and the tokenizer on 120,000 strings. Compare with the tokenizer file itself:
  the `transformers` wrapper (5.27) drops its digit rule.
- `small_chat` is a random model of the same structure, for simulation tests.

## Step 20: the chat model on the SoC

- **Result**: the simulated RTL answers "What is the capital of France?" with "The
  capital of France is Paris.", tokens and logit hash equal to the reference.
  **No RTL change.**

| SmolLM2-135M-Instruct, 45-token run | Cycles | At 131 MHz |
|---|---:|---:|
| Generated token | 2.45M | 53 tokens/s |
| ... NPU / VPU busy (both: 75K) | 2.24M / 278K | |
| Prompt token | 689K | 190 tokens/s |
| Question to the first new token (37 tokens) | 27.3M | 208 ms |

- 9x the weights of stories15M, 7.8x the cycles: 576-byte rows need no padding.
- **Image**: the header grew from 32 to 48 words (K/V heads, W2's second block, stop
  tokens); the old fields did not move.
- **C program**: only the NPU + VPU and native builds know the new structure, so
  the published baselines stay: NPU only is byte-identical, CPU only differs by two
  swapped stack stores.
- **Testbench memory**: 4 KiB pages from a pool instead of one map entry per word
  (`MEM_MB`, 256 for this model). About 5% faster too.
- **Tests**: `small_chat` on the RTL in five stress configurations and with every logit
  checked; sharing the wrong K/V heads, or using W2's first block twice, fails.
- Step 18's stories15M decode is now 314.6K (was 314.5K, +0.03%): the program changed,
  the hardware did not. 308x the CPU alone.

### `make chat`

- **Problem**: a new simulation per message would read the whole conversation again
  (0.7M cycles per token).
- **Choice**: one simulation for the whole conversation. The program marks that it wants
  a message and polls a header word; the testbench reads the message from stdin into
  memory and raises the word, as a host would. The KV cache keeps the earlier turns.
- An answer cut by `LIMIT` leaves its last token out of the KV cache: it is sent
  again in front of the next message.
- **Faster simulator** for `make demo` and `make chat`: no waves, compiled with a
  profile of itself (1.4-1.6x). Verilator threads did not help.
- **Checked**: every answer against the reference, over three turns with cut and
  complete answers; a message that is too long, a full conversation (64-token
  context), end of input.

| Three-turn chat | First new token at 131 MHz | Simulated in |
|---|---:|---:|
| First message | 208 ms | 55 s |
| Second | 122 ms | 43 s |
| Third | 100 ms | 23 s |

## Step 22: guessing tokens (speculative decoding)

- **Problem**: generation reads every weight for one token. The NPU's matmul mode runs 4
  tokens on one read, but only the prompt's tokens are known in advance.
- **Idea**: guess up to 3 next tokens, run them with the known one in one pass, keep them
  up to the first wrong guess. **Same output, no RTL change.**

| | stories15M | SmolLM2 chat |
|---|---:|---:|
| Pass of 1 token | 316K cycles | 2.45M cycles |
| Pass of 4 (all with logits) | 442K (1.40x) | 3.23M (1.32x) |
| Speedup, 60 held-out prompts (reference's passes x RTL cost) | **1.39x** | **1.33x** |
| ... slowest, median, fastest prompt | 1.17x, 1.40x, 1.73x | 1.08x, 1.29x, 2.91x |
| Speedup measured on the RTL, held-out prompts | 1.40x (8 prompts, 100 tokens each) | 1.43x (5 prompts, 40 tokens each) |
| Tokens per second at 131 MHz, from the 60 prompts | 416 -> about 575 | 53 -> about 70 |

- One of the 5 chat prompts reached 2.58x and lifts their average: the 60 are the fairer figure.
- Very short answers (under about 10 tokens) gain nothing.

### Where guesses come from

| Source | stories15M alone | Chat alone |
|---|---:|---:|
| The text so far: what followed the same last 2 to 6 tokens | 1.05x | 1.21x |
| A table built from the model's own answers | 1.37x | 1.07x |
| Both, table also from public text (chosen) | 1.41x | 1.33x |

(Early experiment, other held-out prompts than above.)

- **Table size**: 512 KB (32K entries) guesses as well as 8 MB. An entry that predicts no better
  than a shorter one is dropped, and the most useful are kept.
- **When to stop guessing**: a guess has a sureness; guessing ends when the chance that all are
  right falls below 10%.
- The table is not committed: `make draft` builds it from TinyStories and Dolly text and the
  model's own answers. `make demo` and `make chat` use it if it is there.

### How

- The last layer and argmax now run on the whole batch (`classify`), a logits row per token.
- **A wrong guess needs no cleanup**: the next pass overwrites its K and V, and attention
  reads only a token's own past.
- The guesser (`sw/llm/draft.c`) runs on the CPU, integer only; `ref/draft.py` is its reference.
- CPU-only and NPU-only programs are byte-identical to before. Without guessing, the VPU
  build takes the same time on stories15M (314.7K, was 314.6K); the small random model,
  where the CPU's part is larger, takes 14.3K (was 13.7K).

### Checked

- Tokens and the hash of the kept logits equal the reference: small models, both real models,
  slow and jittery memory, three-turn chat. The number of passes equals the reference's.
- C guesses equal Python's (`tests/test_draft.py`).
- `make draft-test`: tables with a quarter of the entries wrong, runs ending mid-batch. All
  7 planted bugs are caught. A first version missed two: its table almost never guessed wrong.
- Not measured: energy. It should drop with the cycles.

## Step 23: a larger chat model (SmolLM2-360M)

- **Problem**: the 135M model is often wrong on easy questions.
- **Options**: 360M, same structure; Qwen2.5-0.5B (bias terms, another tokenizer);
  SmolLM2-1.7B (vectors of 2048, over the units' 1024).
- **Choice**: SmolLM2-360M-Instruct. **No RTL change.**

| | 135M | 360M |
|---|---:|---:|
| Perplexity, neutral text, float -> int8 | 16.26 -> 17.15 (+5.5%) | 11.81 -> 12.39 (+4.9%) |
| Same argmax as float, answers | 92.4% | 95.1% |
| Largest activation (Q16.16 holds 32,768) | 25,714 | 22,836 |
| Cycles per generated token | 2.45M | 6.25M |
| Tokens per second at 131 MHz | 53 | 21 |
| Question (37 tokens) to the first new token | 208 ms | 520 ms |
| Speedup from guessing, 60 held-out prompts | 1.36x | 1.33x |
| ... slowest, median, fastest prompt | 0.98x, 1.30x, 2.86x | 1.03x, 1.25x, 2.81x |
| Tokens per second with guessing | about 73 | about 28 |

### The system prompt matters more than the size

With the models' default prompt, the 360M often refuses ("as an AI, I can't perform
calculations"). The float model does too; int8 makes it worse (22 sums right, float 38).
Right answers in int8:

| System prompt | 135M, 60 sums | 360M, 60 sums | 135M, 40 facts | 360M, 40 facts |
|---|---:|---:|---:|---:|
| Default ("... named SmolLM, trained by Hugging Face") | 21 | 22 | 30 | 28 |
| "You are a helpful assistant." | 26 | 41 | 34 | 40 |
| "Answer the question directly and briefly." (chosen) | 33 | **46** | 33 | **40** |

- `make chat` and `make ref-chat` use the chosen prompt, for both models. `make llm-sim`
  keeps the default, so its numbers compare with step 20's.
- The prompts were chosen on these same questions: expect a little less on others.
- 2-digit multiplication still fails (1 of 10).

### What changed

- FFN vectors of 2560: W2 in up to 4 blocks (`w2b` holds those after the first). 2560 / 3 is
  not whole, so 4 blocks of 640.
- Model sizes are read from the weight file. Simulated memory: 512 MB for this model.
- `make draft` builds the chat tables from answers to the new prompt, so step 22's 1.33x for
  the 135M became 1.36x. Its processes now share one copy of the weights.
- `make chat-model`, `ref-chat` and `chat` use the 360M; `CHAT=smollm2` picks the 135M.

### Checked

- Float logits within 0.0001 of the official library.
- RTL tokens and logit hash equal the reference. With guessing, tokens and pass counts too
  (3 held-out prompts per model), and a two-turn `make chat`.
- `small_chat4`, a random model of the same structure (15 heads share 5, 4 blocks): six
  memory and core configurations, every logit, `make draft-test`. Three planted bugs (same
  block twice, wrong layer stride, wrong shared head) give wrong tokens.

## Step 24: DRAM timing

- **Problem**: every result assumed a fixed 30-cycle latency and 64 bytes every cycle. Real
  DRAM has rows, banks, refresh and a controller.
- **Options**: DRAMSim3 or Ramulator linked into the simulator; or a model of our own.
- **Choice**: our own, `tb/dram.sv`, behind the same AXI port: `DRAM=ddr4`, `ddr5`, `ddr4x32`,
  `ddr4x16`. Runtime switch, no new dependency; the fixed latency stays the default. One
  channel, per transaction as in gem5's controller, whose timing values it uses. Controller and PHY: 40 ns
  (assumed; also run at 140).
- **No RTL or software change.**

### Results (`make dram`, docs/dram.md; 131 MHz, every output matches)

| Cycles per generated token | Fixed latency | DDR4-2400 | DDR5-4400 | DDR4, 9.6 GB/s | DDR4, 4.8 GB/s |
|---|---:|---:|---:|---:|---:|
| stories15M | 314.8K | 308.0K | 311.3K | 319.3K | 568.7K |
| Chat 135M | 2.45M | 2.40M | 2.41M | 2.48M | 4.40M |
| Chat 360M | 6.25M | 6.20M | 6.23M | 6.41M | 11.43M |

- **The units are safe**: the SoC's port takes 8.4 GB/s, one DDR4 channel gives 19.2. The 64
  reads in flight hide row changes and refreshes. 95% of accesses hit an open row.
- **DDR5 adds nothing**: more bandwidth, which the port cannot take, at about the same latency.
- **The speedup was too high**: 308x becomes **182x** on DDR4 (268x with a controller 100 ns slower).
  The CPU alone waits for memory: 30 cycles are 229 ns, DDR4 took 65. 97.0M -> 56.2M cycles.
- Prompt tokens gain too (64.7K -> 56.7K): the VPU's short transfers wait less.

### Checked

- `make dram-test`: 9 traffic patterns on 4 kinds, about 370K commands each, against the rules in
  `scripts/dram_check.py`, which only sees the commands. 16 planted timing bugs are caught.
- By hand: sequential reads 18.28 GB/s (19.2 less refresh is 18.35); new rows of one bank 48.5 ns
  each (tRC plus refresh is 48.3).
- On DRAM timing: `make soc-test`, the core's programs, 200 random programs, `make draft-test`,
  every logit of the small model. Without fences 23 of 64 reads are stale (DDR4), with them 0.
- Not modeled: command bus conflicts, power-down, a second rank or channel.

## Step 25: energy on DDR4 timing

- **Problem**: step 24 changed the CPU-only time, so the 136x of steps 16 to 18 no longer held.
- **Choice**: the same flow (`make power`) with `DRAM=ddr4`, with and without clock gates in one run.
  `--fixed` keeps the old memory.

| stories15M, one generated token | CPU only | NPU + VPU | Less energy |
|---|---:|---:|---:|
| On chip, fixed latency (step 18) | 51.3 mJ | 378 µJ | 136x |
| **On chip, DDR4-2400** | 33.4 mJ | **374 µJ** | **89x** |
| ... with DRAM, bytes asked for | 34.8 to 36.1 mJ | 1.8 to 3.2 mJ | 19x to 11x |
| ... with DRAM, whole 64-byte bursts | 54.7 to 75.9 mJ | 1.8 to 3.3 mJ | 30x to 23x |

- **Better than time alone says** (136x x 182 / 308 = 80x): the core works harder when it waits less, 78 mW against 69.
- **DRAM bursts**: the CPU alone reads 4 bytes at a time, but DRAM moves 64: 4.2M bursts a token
  against 0.28M. The old count flattered it.
- **Found**: `make power` had been broken since the chat models: tokens are printed as they come,
  so a marker line no longer starts the line.
- **Checked**: gate-level outputs equal the RTL's for the core, NPU and VPU, gated or not, on the DDR4 run and the
  units' whole test suites.
