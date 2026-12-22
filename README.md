# Heterogeneous LLM SoC

A RISC-V SoC that runs a small language model: a 2-wide out-of-order core
([core/](core), from
[2-Wide-Superscalar-Out-of-Order-RISC-V-Core](https://github.com/steve-cho0101/2-Wide-Superscalar-Out-of-Order-RISC-V-Core))
controls an NPU for matrix multiplies and a VPU for element-wise math, all
in int8 and fixed point. Simulated first, then run on an AWS F2 FPGA.

Design: [docs/spec.md](docs/spec.md). Decisions: [docs/design-log.md](docs/design-log.md).

![Block diagram of the SoC](docs/soc-diagram.svg)

<details>
<summary>NPU and VPU</summary>

![Block diagram of the NPU](docs/npu-diagram.svg)

![Block diagram of the VPU](docs/vpu-diagram.svg)

</details>

## Getting the code

```
git clone --recursive <this repo>
# or, after a plain clone:
git submodule update --init
```

## Status

- Step 1 done: the core runs its test programs behind AXI bridges and a
  memory model, matching the reference model.
- Step 2 done: Python reference of the fixed-point model (`ref/`), checked
  against llama2.c; 97.5% argmax agreement with the float model.
- Step 3 done: the model in C on the core, CPU only (`sw/llm/`), matching
  the reference bit for bit: 99.8M cycles per token for stories15M
  (1.23M for the small model), at 30-cycle memory latency.
- Step 4 done: MMIO block, uncached address decode, command queues and a
  copy engine (DMA); every ordering rule has a test that fails without it.
- Step 5 done: the NPU (split-K matvec on a systolic array, with its own
  DMA). stories15M: 100M -> 5.1M cycles per token, matching the reference.
- Step 6 done: the VPU (element-wise ops, softmax, norms, quantize, argmax).
  stories15M with NPU and VPU: 335K cycles per token (98.9M CPU only),
  matching the reference.
- Step 7: measured where a token's cycles go; the NPU reads its vector
  scale from memory (the CPU waits only for the token) and the VPU's
  divider is shorter. stories15M: 318K cycles per token, 311x CPU only;
  `make results` writes [docs/results.md](docs/results.md).

```
rtl/        soc_top, D-side router, AXI bridges, arbiter, uncached decode,
            MMIO block, command queue, copy engine, NPU, VPU
tb/         testbench, AXI memory model
sw/tests/   test programs compared with the reference model (plus core/sw/tests)
sw/soc_tests/  self-checking tests of MMIO and the ordering rules
sw/common/  soc.h: MMIO addresses, commands, the wait routine
sw/llm/     the model program: fixed-point ops and forward pass in C
scripts/    reference model with the SoC's memory, random-test runner, download
ref/        Python reference: float model, fixed-point model, integer ops
tests/      tests of the Python reference
```

## Running

Requires Verilator 5, a RISC-V GCC (`riscv64-unknown-elf-gcc`) and Python 3.

```sh
make lint                       # lint the SoC RTL
make check TEST=uncached        # run a program, compare with the reference model
make test                       # every program
make test JITTER=40 WR_DELAY=100   # random memory latency, slow writes
make random N=100               # random programs (data cached)
make urandom N=100              # random programs (data uncached)
make sim TEST=stream TRACE=0    # no commit trace, for long runs
make soc-test                   # MMIO, copy engine, ordering rules, NPU, VPU
make soc-test MMIO_LAT=60       # slow MMIO reads: shows stale reads without the dependency

make models                     # download stories15M (models/, not committed)
make ref-test                   # reference: op tests, golden tokens
make ref-float-check            # float reference vs llama2.c run.c
make ref-compare                # fixed point vs float
python3 -m ref.run --mode fixed --prompt "Once upon a time"

make llm-host                   # the C model natively, vs the reference
make llm-sim MAX_CYCLES=20000000   # ... on the SoC: output check, cycles per token
make llm-sim LLM_MODEL=stories15M LLM_STEPS=2 MAX_CYCLES=600000000
make llm-sim LLM_NPU=1 LLM_MODEL=stories15M LLM_STEPS=8 MAX_CYCLES=600000000   # matvecs on the NPU
make llm-sim LLM_VPU=1 LLM_MODEL=stories15M LLM_STEPS=8 MAX_CYCLES=600000000   # NPU and VPU
make llm-sim LLM_NPU=1 LLM_PROF=1 ...   # NPU build, CPU time per kind of op
make results                    # all three configurations, both models -> docs/results.md (~20 min)
```

The reference also needs numpy and pytest.
