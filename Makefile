# Build and test flow. Tools: Verilator 5, a RISC-V GCC, Python 3.
# The core (core/, a submodule): its RTL (minus its own soc/ test system),
# test programs, linker script and reference model.
#
#   make lint                 Verilator lint of the SoC RTL
#   make sw                   build every program (core/sw/tests and sw/tests)
#   make sim  TEST=smoke      run one program on the SoC (WAVE=1 for wave.vcd,
#                             TRACE=0 to skip the commit trace)
#   make iss  TEST=smoke      run it on the reference model
#   make check TEST=smoke     both, then compare the commit traces
#   make test                 check every program
#   make random N=100         random programs (core/scripts/gen_random.py),
#                             seeds START..START+N-1; data in the cached range
#   make urandom N=100        the same programs with their data in the
#                             uncached range (TEST=urand_<seed> for one)
#
#   make models               download stories15M and its tokenizer (models/)
#   make ref-test             tests of the Python reference (ops, golden tokens)
#   make ref-float-check      float reference vs llama2.c's run.c: same text
#   make chat-model           download SmolLM2-135M-Instruct (270 MB)
#   make ref-chat             chat with it in the fixed-point reference (no RTL)
#   make ref-compare          fixed point vs float: agreement, sample text
#
#   make llm-host             the model program (sw/llm) natively, vs the reference
#   make llm-sim              ... on the SoC in simulation: output vs the reference,
#                             cycles per token (LLM_MODEL=small|stories15M|smollm2,
#                             LLM_STEPS=8, LLM_PROMPT=<text or ids>; LLM_BENCH=1: a
#                             64-token prompt; LLM_ALL=1: logits at prompt positions too)
#   make demo                 type a prompt, watch the simulated SoC write the story
#                             (STEPS=60 tokens with the prompt, at most 256; PROMPT="...")
#   make chat                 chat with SmolLM2-135M on the simulated SoC (make chat-model first;
#                             LIMIT=60 tokens per answer; PROMPT="..." asks once)
#   make results              cycles per token, three configurations, both models
#                             (docs/results.md)
#   make synth                Yosys: cells, SRAM bits and longest path per block
#                             (scripts/synth.py; the VPU only with --only vpu)
#   make power                energy per token (docs/power.md; needs Docker and the
#                             netlists of scripts/orfs/run.sh)
#   make f2-test              the AWS F2 wrapper (fpga/) in simulation, with mocks of AWS's parts
#   make f2-sim               the model program through it (LLM_MODEL=, SOC_DIV=20.0, HALF=1)
#   make clean
#
# Memory: MEM_LATENCY=30 cycles per access, plus 0..JITTER random cycles
# (SEED= picks them), plus WR_DELAY for writes. Core: PRED=0/1/2, ICACHE=/DCACHE= bytes, MSHRS=, WIDTH=1/2.
# MMIO_LAT=: cycles an MMIO read takes before it samples its register.
# MEM_QUEUE=: requests of each kind the memory holds (reads in flight).
# MEM_MB=: how much it can hold (a power of two).

TEST        ?= smoke
N           ?= 20
START       ?= 1
MAX_CYCLES  ?= 1000000
SOC_MAX_CYCLES ?= 40000000
MEM_LATENCY ?= 30
JITTER      ?= 0
WR_DELAY    ?= 0
SEED        ?= 1
PRED        ?= 2
ICACHE      ?= 4096
DCACHE      ?= 4096
MSHRS       ?= 4
WIDTH       ?= 2
MMIO_LAT    ?= 2
MEM_QUEUE   ?= 64
MEM_MB      ?= $(if $(filter smollm2,$(LLM_MODEL)),256,64)
TRACE       ?= 1

RISCV_PREFIX ?= riscv64-unknown-elf-
CC      := $(RISCV_PREFIX)gcc
OBJCOPY := $(RISCV_PREFIX)objcopy
OBJDUMP := $(RISCV_PREFIX)objdump
PYTHON  ?= python3
VERILATOR ?= verilator

CORE  := core
BUILD := build

# RTL: the packages first, then everything else (the core's own soc/ wrapper
# also defines soc_top, so it is left out)
CORE_RTL := $(CORE)/rtl/core_pkg.sv $(sort $(filter-out $(CORE)/rtl/core_pkg.sv $(CORE)/rtl/soc/%,$(shell find $(CORE)/rtl -name '*.sv')))
SOC_RTL  := rtl/soc_pkg.sv $(sort $(filter-out rtl/soc_pkg.sv,$(wildcard rtl/*.sv)))
RTL      := $(CORE_RTL) $(SOC_RTL)
TB       := tb/axi_mem.sv tb/soc_tb.sv

VERILATOR_FLAGS := -Wall -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM --timing -j 0

# io_order needs the core's own test devices (core/rtl/soc/uc_dev.sv)
TESTS  := $(filter-out io_order,$(sort $(basename $(notdir $(wildcard $(CORE)/sw/tests/*.S $(CORE)/sw/tests/*.c sw/tests/*.S sw/tests/*.c)))))
SOC_TESTS := $(sort $(basename $(notdir $(wildcard sw/soc_tests/*.c))))
CFLAGS := -march=rv32im_zicsr -mabi=ilp32 -O2 -nostdlib -nostartfiles -ffreestanding \
          -mno-relax -T $(CORE)/sw/common/link.ld

.PHONY: all lint sw sim iss check test random urandom models chat-model ref-chat ref-test ref-float-check ref-compare \
        soc-test llm-host llm-sim llm-prep demo chat f2-sim f2-bin f2-test results synth power clean
.SECONDARY:

all: lint

# ---------------------------------------------------------------------------
# RTL
# ---------------------------------------------------------------------------
lint:
	$(VERILATOR) --lint-only $(VERILATOR_FLAGS) --top-module soc_top $(RTL)

# One build per configuration and per RTL content: the hash in the name
# rebuilds after any edit (make 3.81 on macOS compares whole seconds, so an
# edit in the same second as a build would otherwise be missed)
RTL_HASH := $(shell cat $(RTL) $(TB) | shasum | cut -c1-10)
SIM_DIR  := $(BUILD)/sim/lat$(MEM_LATENCY)_j$(JITTER)_wd$(WR_DELAY)_p$(PRED)_c$(ICACHE)_$(DCACHE)_m$(MSHRS)_w$(WIDTH)_io$(MMIO_LAT)_q$(MEM_QUEUE)$(if $(filter-out 64,$(MEM_MB)),_mb$(MEM_MB))_$(RTL_HASH)
SIM_BIN  := $(SIM_DIR)/Vsoc_tb

# Rebuilt from an empty folder: Verilator's incremental rebuild of a --binary
# can break after an RTL change (as in core/Makefile)
$(SIM_BIN): $(RTL) $(TB)
	@rm -rf $(SIM_DIR)
	@mkdir -p $(BUILD)/sim
	$(VERILATOR) --binary $(VERILATOR_FLAGS) -Wno-BLKSEQ --trace-vcd --top-module soc_tb \
	  -GMEM_LAT=$(MEM_LATENCY) -GJITTER=$(JITTER) -GWR_DELAY=$(WR_DELAY) -GPRED=$(PRED) -GIC_BYTES=$(ICACHE) \
	  -GDC_BYTES=$(DCACHE) -GMSHRS=$(MSHRS) -GWIDTH=$(WIDTH) -GMMIO_LAT=$(MMIO_LAT) -GMEM_QUEUE=$(MEM_QUEUE) -GMEM_MB=$(MEM_MB) \
	  --Mdir $(SIM_DIR) -o Vsoc_tb $(RTL) $(TB)

sim: $(SIM_BIN) $(BUILD)/sw/$(TEST).hex
	$(SIM_BIN) +HEX=$(BUILD)/sw/$(TEST).hex +MAX_CYCLES=$(MAX_CYCLES) +SEED=$(SEED) \
	  $(if $(filter 1,$(TRACE)),+TRACE=$(BUILD)/sim/$(TEST).trace) $(if $(WAVE),+WAVE)

# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------
sw: $(TESTS:%=$(BUILD)/sw/%.hex)

$(BUILD)/sw/%.elf: $(CORE)/sw/tests/%.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $< -o $@

$(BUILD)/sw/%.elf: $(CORE)/sw/tests/%.c $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(CORE)/sw/common/crt0.S $< -o $@

$(BUILD)/sw/%.elf: sw/tests/%.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $< -o $@

$(BUILD)/sw/%.elf: sw/tests/%.c $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(CORE)/sw/common/crt0.S $< -o $@

$(BUILD)/sw/%.elf: sw/soc_tests/%.c sw/common/soc.h sw/llm/ops.c sw/llm/ops.h sw/llm/llm.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common -Isw/llm $(CORE)/sw/common/crt0.S $< sw/llm/ops.c -lgcc -o $@

# Random programs from the seed in the name; urand_ moves the data area
# (base register s0) to the uncached range
$(BUILD)/random/rand_%.S: $(CORE)/scripts/gen_random.py
	@mkdir -p $(dir $@)
	$(PYTHON) $(CORE)/scripts/gen_random.py --seed $* > $@

$(BUILD)/random/urand_%.S: $(BUILD)/random/rand_%.S
	sed 's/la s0, data/li s0, 0x40000000/' $< > $@
	@grep -q 'li s0, 0x40000000' $@ || (echo "urand: data base not found in $<"; rm -f $@; exit 1)

$(BUILD)/sw/%.elf: $(BUILD)/random/%.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $< -o $@

$(BUILD)/sw/%.hex: $(BUILD)/sw/%.elf
	$(OBJCOPY) -O binary $< $(BUILD)/sw/$*.bin
	$(PYTHON) $(CORE)/scripts/bin2hex.py $(BUILD)/sw/$*.bin $@
	$(OBJDUMP) -d $< > $(BUILD)/sw/$*.dump

# ---------------------------------------------------------------------------
# Reference model and comparison
# ---------------------------------------------------------------------------
iss: $(BUILD)/sw/$(TEST).hex
	@mkdir -p $(BUILD)/iss
	$(PYTHON) scripts/iss_soc.py $< > $(BUILD)/iss/$(TEST).trace

check: sim iss
	$(PYTHON) $(CORE)/scripts/compare_trace.py $(BUILD)/sim/$(TEST).trace $(BUILD)/iss/$(TEST).trace

test:
	@fail=0; for t in $(TESTS); do \
	  echo "=== $$t"; \
	  $(MAKE) --no-print-directory check TEST=$$t || fail=1; \
	done; exit $$fail

RUN_FLAGS = --start $(START) --count $(N) -- MEM_LATENCY=$(MEM_LATENCY) JITTER=$(JITTER) WR_DELAY=$(WR_DELAY) \
            PRED=$(PRED) ICACHE=$(ICACHE) DCACHE=$(DCACHE) MSHRS=$(MSHRS) WIDTH=$(WIDTH) MMIO_LAT=$(MMIO_LAT) MEM_QUEUE=$(MEM_QUEUE)

random:
	$(PYTHON) scripts/run_random.py --prefix rand $(RUN_FLAGS)

urandom:
	$(PYTHON) scripts/run_random.py --prefix urand $(RUN_FLAGS)

# ---------------------------------------------------------------------------
# Python reference (ref/)
# ---------------------------------------------------------------------------
PROMPTS := "Once upon a time" "Lily wanted a red ball" "The dragon"

models:
	$(PYTHON) scripts/download.py

chat-model:
	$(PYTHON) scripts/download.py chat

# Chat with SmolLM2-135M-Instruct in the Python fixed-point model
ref-chat:
	@$(PYTHON) -m ref.chat

ref-test:
	$(PYTHON) -m pytest tests -q

$(BUILD)/llama2c/run: models/run.c
	@mkdir -p $(dir $@)
	cc -O2 -o $@ $< -lm

ref-float-check: $(BUILD)/llama2c/run
	@for p in $(PROMPTS); do \
	  $(BUILD)/llama2c/run models/stories15M.bin -z models/tokenizer.bin -t 0 -n 100 -i "$$p" 2>/dev/null > $(BUILD)/llama2c/c.txt; \
	  $(PYTHON) -m ref.run --mode float --steps 100 --prompt "$$p" > $(BUILD)/llama2c/py.txt; \
	  if cmp -s $(BUILD)/llama2c/c.txt $(BUILD)/llama2c/py.txt; then echo "same text: $$p"; \
	  else echo "DIFFERENT: $$p"; exit 1; fi; \
	done

ref-compare:
	$(PYTHON) -m ref.run --mode compare --steps 120 --prompt "Once upon a time"

# Self-checking SoC tests (sw/soc_tests): pass = exit code 0. The small
# model's image gives the VPU test its LUTs and constants.
SOC_IMG := $(BUILD)/llm/soc_test.img

$(SOC_IMG): ref/*.py
	@mkdir -p $(dir $@)
	$(PYTHON) -m ref.export --model small --steps 1 -o $@

soc-test: $(SIM_BIN) $(SOC_TESTS:%=$(BUILD)/sw/%.hex) $(SOC_IMG)
	@for t in $(SOC_TESTS); do \
	  ($(SIM_BIN) +HEX=$(BUILD)/sw/$$t.hex +IMAGE=$(SOC_IMG) +MAX_CYCLES=$(SOC_MAX_CYCLES) +SEED=$(SEED) > $(SIM_DIR)/$$t.log 2>&1; \
	   echo $$? > $(SIM_DIR)/$$t.rc) & \
	done; wait; \
	fail=0; for t in $(SOC_TESTS); do \
	  rc=`cat $(SIM_DIR)/$$t.rc`; grep -E "^(mmio|copy|order|npu|vpu):" $(SIM_DIR)/$$t.log || true; \
	  if [ $$rc -ne 0 ] || ! grep -q "^PASS" $(SIM_DIR)/$$t.log; then echo "FAIL: $$t"; tail -3 $(SIM_DIR)/$$t.log; fail=1; fi; \
	done; exit $$fail

# ---------------------------------------------------------------------------
# The model program (sw/llm): CPU only, LLM_NPU=1, LLM_VPU=1 (NPU and VPU)
# ---------------------------------------------------------------------------
LLM_MODEL  ?= small
LLM_ALL    ?= 0
LLM_BENCH  ?= 0
# 64 prompt tokens: 63 prefill positions, then 8 with logits
ifeq ($(LLM_BENCH),1)
LLM_STEPS  ?= 71
ifneq ($(filter small small_chat,$(LLM_MODEL)),)
LLM_PROMPT ?= $(shell echo 1 $$(seq 3 65) | tr ' ' ',')
else
LLM_PROMPT ?= Once upon a time there was a little girl named Lily. She loved to play outside in the park with her dog Max. One sunny day they found a big red ball under a tree. Lily threw the ball and Max ran to get it. They played all day and then they went home to eat
endif
endif
ifeq ($(LLM_MODEL),smollm2)
LLM_PROMPT ?= What is the capital of France?
LLM_STEPS  ?= 45
endif
LLM_STEPS  ?= 8
ifneq ($(filter small small_chat,$(LLM_MODEL)),)
LLM_PROMPT ?= 1,483,321,351
else
LLM_PROMPT ?= Once upon a time
endif
LLM_NPU    ?= 0
LLM_PROF   ?= 0
LLM_VPU    ?= 0
# The prompt's hash is in the name, so a new prompt makes a new image
LLM_NAME   := $(LLM_MODEL)_$(LLM_STEPS)_$(shell printf '%s' '$(LLM_PROMPT)' | shasum | cut -c1-6)$(if $(filter 1,$(LLM_ALL)),_all)
LLM_ELF    := $(if $(filter 1,$(LLM_VPU)),llm_vpu,$(if $(filter 1,$(LLM_NPU)),llm_npu,llm)$(if $(filter 1,$(LLM_PROF)),_prof))
LLM_RUN    := $(LLM_NAME)_$(LLM_ELF)
LLM_IMG    := $(BUILD)/llm/$(LLM_NAME).img
LLM_SRC    := sw/llm/model.c sw/llm/ops.c
LLM_HDR    := sw/llm/llm.h sw/llm/ops.h

$(LLM_IMG): ref/*.py
	@mkdir -p $(dir $@)
	$(PYTHON) -m ref.export --model $(LLM_MODEL) --steps $(LLM_STEPS) -o $@ \
	  $(if $(filter small small_chat,$(LLM_MODEL)),--prompt-tokens "$(LLM_PROMPT)",--prompt "$(LLM_PROMPT)") \
	  $(if $(filter 1,$(LLM_ALL)),--all-logits)

$(BUILD)/llm/host: sw/llm/host.c $(LLM_SRC) $(LLM_HDR)
	@mkdir -p $(dir $@)
	cc -O2 -Wall -Wextra -o $@ sw/llm/host.c $(LLM_SRC)

$(BUILD)/sw/llm.elf: sw/llm/main_soc.c $(LLM_SRC) $(LLM_HDR) sw/common/soc.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common $(CORE)/sw/common/crt0.S sw/llm/main_soc.c $(LLM_SRC) -lgcc -o $@

# NPU and VPU (LLM_VPU=1)
$(BUILD)/sw/llm_vpu.elf: sw/llm/main_soc.c $(LLM_SRC) $(LLM_HDR) sw/common/soc.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common -DLLM_NPU -DLLM_VPU $(CORE)/sw/common/crt0.S sw/llm/main_soc.c $(LLM_SRC) -lgcc -o $@

# ... without the logit hash (make demo)
$(BUILD)/sw/llm_demo.elf: sw/llm/main_soc.c $(LLM_SRC) $(LLM_HDR) sw/common/soc.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common -DLLM_NPU -DLLM_VPU -DLLM_DEMO $(CORE)/sw/common/crt0.S sw/llm/main_soc.c $(LLM_SRC) -lgcc -o $@

# Matvecs on the NPU; _prof: cycles per kind of work (LLM_PROF=1)
$(BUILD)/sw/llm_npu_prof.elf: sw/llm/main_soc.c $(LLM_SRC) $(LLM_HDR) sw/common/soc.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common -DLLM_NPU -DLLM_PROF $(CORE)/sw/common/crt0.S sw/llm/main_soc.c $(LLM_SRC) -lgcc -o $@

$(BUILD)/sw/llm_npu.elf: sw/llm/main_soc.c $(LLM_SRC) $(LLM_HDR) sw/common/soc.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common -DLLM_NPU $(CORE)/sw/common/crt0.S sw/llm/main_soc.c $(LLM_SRC) -lgcc -o $@

llm-host: $(BUILD)/llm/host $(LLM_IMG)
	$(BUILD)/llm/host $(LLM_IMG) > $(BUILD)/llm/$(LLM_NAME).host.out
	@cmp -s $(BUILD)/llm/$(LLM_NAME).host.out $(LLM_IMG:.img=.expected) && echo "host output matches the reference" \
	  || (echo "MISMATCH"; diff $(BUILD)/llm/$(LLM_NAME).host.out $(LLM_IMG:.img=.expected); exit 1)

# A faster simulator for make demo and make chat: no waves, and compiled twice,
# the second time with a profile of the first (clang; without it, once)
FAST_DIR  := $(BUILD)/sim/fast_$(RTL_HASH)
FAST_BIN  := $(FAST_DIR)/Vsoc_tb
PROFDATA  := $(shell xcrun -f llvm-profdata 2>/dev/null || command -v llvm-profdata)
TRAIN_IMG := $(BUILD)/llm/small_chat_train.img
FAST_SIM   = $(VERILATOR) --binary $(VERILATOR_FLAGS) -Wno-BLKSEQ -O3 --top-module soc_tb -GMEM_MB=256 \
  -MAKEFLAGS OPT_FAST=-O2 --Mdir $(1) -o Vsoc_tb $(2) $(RTL) $(TB) > $(1).log 2>&1 || (tail -20 $(1).log; exit 1)

$(TRAIN_IMG): ref/*.py
	@mkdir -p $(dir $@)
	@$(PYTHON) -m ref.export --model small_chat --steps 40 -o $@ \
	  --prompt-tokens $(shell echo 1 $$(seq 3 34) | tr ' ' ',') > /dev/null

$(FAST_BIN): $(RTL) $(TB) | $(BUILD)/sw/llm_demo.hex $(TRAIN_IMG)
	@echo "building the fast simulator (about half a minute)"
	@rm -rf $(FAST_DIR) $(FAST_DIR)_gen
	@mkdir -p $(BUILD)/sim
ifneq ($(PROFDATA),)
	@$(call FAST_SIM,$(FAST_DIR)_gen,-CFLAGS -fprofile-instr-generate -LDFLAGS -fprofile-instr-generate)
	@LLVM_PROFILE_FILE=$(FAST_DIR)_gen/raw $(FAST_DIR)_gen/Vsoc_tb +HEX=$(BUILD)/sw/llm_demo.hex +IMAGE=$(TRAIN_IMG) \
	  +MAX_CYCLES=100000000 > /dev/null
	@$(PROFDATA) merge -o $(FAST_DIR)_gen/prof $(FAST_DIR)_gen/raw
	@$(call FAST_SIM,$(FAST_DIR),-CFLAGS "-fprofile-instr-use=$(CURDIR)/$(FAST_DIR)_gen/prof -Wno-profile-instr-unprofiled")
else
	@$(call FAST_SIM,$(FAST_DIR),)
endif

# Type a prompt, watch the simulated SoC write (PROMPT="..." runs one and exits)
STEPS ?= 60
export PROMPT
demo: $(FAST_BIN) $(BUILD)/sw/llm_demo.hex
	@$(PYTHON) scripts/demo.py $(FAST_BIN) $(BUILD)/sw/llm_demo.hex $(STEPS)

# Chat with SmolLM2-135M-Instruct on the simulated SoC (LIMIT: tokens per answer)
LIMIT ?= 60
chat: $(FAST_BIN) $(BUILD)/sw/llm_demo.hex
	@$(PYTHON) scripts/chat.py $(FAST_BIN) $(BUILD)/sw/llm_demo.hex $(LIMIT)

llm-prep: $(SIM_BIN) $(BUILD)/sw/$(LLM_ELF).hex $(LLM_IMG)

results:
	$(PYTHON) scripts/results.py

synth:
	$(PYTHON) scripts/synth.py

power:
	$(PYTHON) scripts/power/run.py

# ---------------------------------------------------------------------------
# FPGA (fpga/README.md): the AWS F2 wrapper and its host program, simulated
# with a mock of AWS's shell, DDR controller and clocks. SOC_DIV: the SoC's
# clock is 1000 MHz / SOC_DIV; HALF=1 runs at half of it.
# ---------------------------------------------------------------------------
SOC_DIV   ?= 20.0
F2_KIT    := $(BUILD)/aws-fpga/hdk/common/shell_stable/design/interfaces
F2_RTL    := $(RTL) fpga/rtl/f2_pkg.sv $(filter-out %/f2_pkg.sv,$(wildcard fpga/rtl/*.sv))
F2_SRC    := $(F2_RTL) $(wildcard fpga/rtl/*.vh fpga/sim/* fpga/host/*.[ch])
F2_DIR    := $(BUILD)/sim/f2_$(SOC_DIV)$(if $(WAVE),_wave)_$(shell cat $(F2_SRC) | shasum | cut -c1-10)
F2_BIN    := $(F2_DIR)/f2_sim
F2_VFLAGS := $(VERILATOR_FLAGS) --timescale 1ns/1ps -Ifpga/rtl -I$(F2_KIT) -Wno-UNDRIVEN -Wno-PINMISSING -Wno-PINCONNECTEMPTY

$(F2_KIT)/cl_ports.vh:
	fpga/setup.sh $(BUILD)/aws-fpga

$(F2_BIN): $(F2_SRC) sw/llm/llm.h | $(F2_KIT)/cl_ports.vh
	@rm -rf $(F2_DIR)
	@mkdir -p $(F2_DIR)
	cc -std=gnu11 -O2 -Wall -Wextra -Ifpga/host -Isw/llm -c fpga/host/soc_host.c -o $(F2_DIR)/soc_host.o
	$(VERILATOR) --cc --exe --build $(F2_VFLAGS) -Wno-BLKSEQ -Wno-DECLFILENAME -Wno-PROCASSINIT -O3 -MAKEFLAGS OPT_FAST=-O2 $(if $(WAVE),--trace-vcd) --top-module f2_tb \
	  -GSOC_DIV=$(SOC_DIV) -CFLAGS -I$(CURDIR)/fpga/host --Mdir $(F2_DIR) -o f2_sim \
	  $(F2_RTL) fpga/sim/mocks.sv fpga/sim/f2_tb.sv fpga/sim/f2_sim.cpp $(CURDIR)/$(F2_DIR)/soc_host.o > $(F2_DIR).log 2>&1 \
	  || (grep -E "%|error" $(F2_DIR).log | head -30; exit 1)

f2-bin: $(F2_BIN)
	@echo $(F2_BIN)

# Clock ratios, slow DDR, the SoC's tests (fpga/sim/test.py, ~1 min)
f2-test:
	$(PYTHON) fpga/sim/test.py

# The model program through the wrapper, checked as in llm-sim
f2-sim: $(F2_BIN) $(BUILD)/sw/llm_vpu.hex $(LLM_IMG)
	$(if $(WAVE),F2_SIM=+WAVE) $(F2_BIN) -m -v $(if $(HALF),-2) -c $(BUILD)/llm/$(LLM_NAME).f2.out $(BUILD)/sw/llm_vpu.hex $(LLM_IMG) > $(BUILD)/llm/$(LLM_NAME).f2.log
	$(PYTHON) scripts/llm_report.py $(BUILD)/llm/$(LLM_NAME).f2.log $(BUILD)/llm/$(LLM_NAME).f2.out $(LLM_IMG:.img=.expected)

llm-sim: $(SIM_BIN) $(BUILD)/sw/$(LLM_ELF).hex $(LLM_IMG)
	$(SIM_BIN) +HEX=$(BUILD)/sw/$(LLM_ELF).hex +IMAGE=$(LLM_IMG) +CONSOLE=$(BUILD)/llm/$(LLM_RUN).soc.out \
	  +MAX_CYCLES=$(MAX_CYCLES) +SEED=$(SEED) > $(BUILD)/llm/$(LLM_RUN).log || (tail -5 $(BUILD)/llm/$(LLM_RUN).log; exit 1)
	@grep -E "^cycles=" $(BUILD)/llm/$(LLM_RUN).log
	$(PYTHON) scripts/llm_report.py $(BUILD)/llm/$(LLM_RUN).log $(BUILD)/llm/$(LLM_RUN).soc.out $(LLM_IMG:.img=.expected) \
	  $(if $(filter small small_chat,$(LLM_MODEL)),,$(if $(filter smollm2,$(LLM_MODEL)),models/smollm2/tokenizer.json,models/tokenizer.bin))

clean:
	rm -rf $(BUILD) wave.vcd
