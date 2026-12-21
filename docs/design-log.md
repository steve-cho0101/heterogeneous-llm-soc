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
