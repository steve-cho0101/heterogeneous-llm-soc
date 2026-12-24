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
#   make chat-model           download SmolLM2-360M-Instruct (724 MB); CHAT=smollm2: the
#                             135M one (270 MB). ref-chat and chat take CHAT= too
#   make ref-chat             chat with it in the fixed-point reference (no RTL)
#   make draft                tables of guessed tokens for faster generation (models downloaded so far)
#   make ref-compare          fixed point vs float: agreement, sample text
#
#   make llm-host             the model program (sw/llm) natively, vs the reference
#   make llm-sim              ... on the SoC in simulation: output vs the reference,
#                             cycles per token (LLM_MODEL=small|stories15M|smollm2|smollm2-360m,
#                             LLM_STEPS=8, LLM_PROMPT=<text or ids>; LLM_BENCH=1: a
#                             64-token prompt; LLM_ALL=1: logits at prompt positions too;
#                             LLM_DRAFT=1: guess tokens, with LLM_VPU=1)
#   make demo                 type a prompt, watch the simulated SoC write the story
#                             (STEPS=60 tokens with the prompt, at most 256; PROMPT="...")
#   make chat                 chat with SmolLM2 on the simulated SoC (make chat-model first;
#                             LIMIT=60 tokens per answer; PROMPT="..." asks once)
#   make draft-test           guessed tokens on the RTL, with the small models
#   make results              cycles per token, three configurations, both models
#                             (docs/results.md)
#   make dram                 the models on DDR4 and DDR5 timing (docs/dram.md)
#   make dram-test            the DRAM timing model against the timing rules
#   make synth                Yosys: cells, SRAM bits and longest path per block
#                             (scripts/synth.py; the VPU only with --only vpu)
#   make power                energy per token (docs/power.md; needs Docker and the
#                             netlists of scripts/orfs/run.sh)
#   make clean
#
# Memory: MEM_LATENCY=30 cycles per access, plus 0..JITTER random cycles
# (SEED= picks them), plus WR_DELAY for writes. Core: PRED=0/1/2, ICACHE=/DCACHE= bytes, MSHRS=, WIDTH=1/2.
# MMIO_LAT=: cycles an MMIO read takes before it samples its register.
# MEM_QUEUE=: requests of each kind the memory holds (reads in flight).
# DRAM=ddr4|ddr5|ddr4x32|ddr4x16: DRAM timing instead of these latencies (tb/dram.sv), at 131 MHz;
# DRAM_NS=: what the controller and PHY add. make dram: the models on each kind (docs/dram.md)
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
DRAM        ?=
DRAM_NS     ?= 40
MEM_MB      ?= $(if $(filter smollm2-360m,$(LLM_MODEL)),512,$(if $(filter smollm2,$(LLM_MODEL)),256,64))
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
TB       := tb/dram.sv tb/axi_mem.sv tb/soc_tb.sv

VERILATOR_FLAGS := -Wall -Wno-UNUSEDSIGNAL -Wno-UNUSEDPARAM --timing -j 0

# io_order needs the core's own test devices (core/rtl/soc/uc_dev.sv)
TESTS  := $(filter-out io_order,$(sort $(basename $(notdir $(wildcard $(CORE)/sw/tests/*.S $(CORE)/sw/tests/*.c sw/tests/*.S sw/tests/*.c)))))
SOC_TESTS := $(sort $(basename $(notdir $(wildcard sw/soc_tests/*.c))))
CFLAGS := -march=rv32im_zicsr -mabi=ilp32 -O2 -nostdlib -nostartfiles -ffreestanding \
          -mno-relax -T $(CORE)/sw/common/link.ld

.PHONY: all lint sw sim iss check test random urandom models chat-model draft draft-test ref-chat ref-test ref-float-check ref-compare \
        soc-test llm-host llm-sim llm-prep demo chat results dram dram-test synth power clean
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

# Run-time arguments for the memory
MEM_ARGS := $(if $(DRAM),+DRAM=$(DRAM) +DRAM_NS=$(DRAM_NS))

sim: $(SIM_BIN) $(BUILD)/sw/$(TEST).hex
	$(SIM_BIN) $(MEM_ARGS) +HEX=$(BUILD)/sw/$(TEST).hex +MAX_CYCLES=$(MAX_CYCLES) +SEED=$(SEED) \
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
            PRED=$(PRED) ICACHE=$(ICACHE) DCACHE=$(DCACHE) MSHRS=$(MSHRS) WIDTH=$(WIDTH) MMIO_LAT=$(MMIO_LAT) MEM_QUEUE=$(MEM_QUEUE) DRAM=$(DRAM) DRAM_NS=$(DRAM_NS)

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

# The chat model for chat-model, ref-chat and chat: smollm2-360m or smollm2 (135M)
CHAT ?= smollm2-360m
chat-model:
	$(PYTHON) scripts/download.py $(if $(filter smollm2-360m,$(CHAT)),chat-360m,chat)

# Tables of guesses, for the chat models that are there: a few minutes (ref/draft.py)
draft:
	$(PYTHON) scripts/download.py text
	$(PYTHON) -m ref.draft --model stories15M
	[ ! -e models/smollm2/model.safetensors ] || $(PYTHON) -m ref.draft --model smollm2
	[ ! -e models/smollm2-360m/model.safetensors ] || $(PYTHON) -m ref.draft --model smollm2-360m

# Chat with the chat model in the Python fixed-point model
ref-chat:
	@$(PYTHON) -m ref.chat --model $(CHAT)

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
	  ($(SIM_BIN) $(MEM_ARGS) +HEX=$(BUILD)/sw/$$t.hex +IMAGE=$(SOC_IMG) +MAX_CYCLES=$(SOC_MAX_CYCLES) +SEED=$(SEED) > $(SIM_DIR)/$$t.log 2>&1; \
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
LLM_DRAFT  ?= 0
# 64 prompt tokens: 63 prefill positions, then 8 with logits
ifeq ($(LLM_BENCH),1)
LLM_STEPS  ?= 71
ifneq ($(filter small%,$(LLM_MODEL)),)
LLM_PROMPT ?= $(shell echo 1 $$(seq 3 65) | tr ' ' ',')
else
LLM_PROMPT ?= Once upon a time there was a little girl named Lily. She loved to play outside in the park with her dog Max. One sunny day they found a big red ball under a tree. Lily threw the ball and Max ran to get it. They played all day and then they went home to eat
endif
endif
ifneq ($(filter smollm2%,$(LLM_MODEL)),)
LLM_PROMPT ?= What is the capital of France?
LLM_STEPS  ?= 45
endif
LLM_STEPS  ?= 8
ifneq ($(filter small%,$(LLM_MODEL)),)
LLM_PROMPT ?= 1,483,321,351
else
LLM_PROMPT ?= Once upon a time
endif
LLM_NPU    ?= 0
LLM_PROF   ?= 0
LLM_VPU    ?= 0
# The prompt's hash is in the name, so a new prompt makes a new image
LLM_NAME   := $(LLM_MODEL)_$(LLM_STEPS)_$(shell printf '%s' '$(LLM_PROMPT)' | shasum | cut -c1-6)$(if $(filter 1,$(LLM_ALL)),_all)$(if $(filter 1,$(LLM_DRAFT)),_draft)
LLM_ELF    := $(if $(filter 1,$(LLM_VPU)),llm_vpu,$(if $(filter 1,$(LLM_NPU)),llm_npu,llm)$(if $(filter 1,$(LLM_PROF)),_prof))
LLM_RUN    := $(LLM_NAME)_$(LLM_ELF)$(if $(DRAM),_$(DRAM)_$(DRAM_NS))
LLM_IMG    := $(BUILD)/llm/$(LLM_NAME).img
LLM_SRC    := sw/llm/model.c sw/llm/ops.c
LLM_HDR    := sw/llm/llm.h sw/llm/ops.h sw/llm/draft.h sw/llm/draft.c

$(LLM_IMG): ref/*.py
	@mkdir -p $(dir $@)
	$(PYTHON) -m ref.export --model $(LLM_MODEL) --steps $(LLM_STEPS) -o $@ \
	  $(if $(filter small%,$(LLM_MODEL)),--prompt-tokens "$(LLM_PROMPT)",--prompt "$(LLM_PROMPT)") \
	  $(if $(filter 1,$(LLM_ALL)),--all-logits) $(if $(filter 1,$(LLM_DRAFT)),--draft)

$(BUILD)/llm/host: sw/llm/host.c $(LLM_SRC) $(LLM_HDR)
	@mkdir -p $(dir $@)
	cc -O2 -Wall -Wextra -o $@ sw/llm/host.c $(LLM_SRC)

$(BUILD)/sw/llm.elf: sw/llm/main_soc.c $(LLM_SRC) $(LLM_HDR) sw/common/soc.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common $(CORE)/sw/common/crt0.S sw/llm/main_soc.c $(LLM_SRC) -lgcc -o $@

# NPU and VPU (LLM_VPU=1)
$(BUILD)/sw/llm_vpu.elf: sw/llm/main_soc.c $(LLM_SRC) $(LLM_HDR) sw/common/soc.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common -DLLM_NPU -DLLM_VPU $(CORE)/sw/common/crt0.S sw/llm/main_soc.c $(LLM_SRC) sw/llm/draft.c -lgcc -o $@

# ... without the logit hash (make demo)
$(BUILD)/sw/llm_demo.elf: sw/llm/main_soc.c $(LLM_SRC) $(LLM_HDR) sw/common/soc.h $(CORE)/sw/common/crt0.S $(CORE)/sw/common/link.ld
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -Wall -Wextra -Isw/common -DLLM_NPU -DLLM_VPU -DLLM_DEMO $(CORE)/sw/common/crt0.S sw/llm/main_soc.c $(LLM_SRC) sw/llm/draft.c -lgcc -o $@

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
FAST_DIR  := $(BUILD)/sim/fast512_$(RTL_HASH)
FAST_BIN  := $(FAST_DIR)/Vsoc_tb
PROFDATA  := $(shell xcrun -f llvm-profdata 2>/dev/null || command -v llvm-profdata)
TRAIN_IMG := $(BUILD)/llm/small_chat_train.img
FAST_SIM   = $(VERILATOR) --binary $(VERILATOR_FLAGS) -Wno-BLKSEQ -O3 --top-module soc_tb -GMEM_MB=512 \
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

# Chat with the chat model on the simulated SoC (LIMIT: tokens per answer)
LIMIT ?= 60
chat: $(FAST_BIN) $(BUILD)/sw/llm_demo.hex
	@$(PYTHON) scripts/chat.py $(FAST_BIN) $(BUILD)/sw/llm_demo.hex $(LIMIT) $(CHAT)

llm-prep: $(SIM_BIN) $(BUILD)/sw/$(LLM_ELF).hex $(LLM_IMG)

# Guessed tokens on the RTL: small models, wrong guesses at every place, runs ending mid-batch
draft-test:
	@$(MAKE) -s llm-prep LLM_VPU=1 LLM_DRAFT=1 LLM_STEPS=57
	@for m in small small_chat small_chat4; do for s in 57 58 59 60; do \
	  $(MAKE) -s llm-sim LLM_VPU=1 LLM_DRAFT=1 LLM_MODEL=$$m LLM_STEPS=$$s MAX_CYCLES=20000000 > $(BUILD)/llm/draft_$$m$$s.txt 2>&1 & done; done; wait; \
	for m in small small_chat small_chat4; do for s in 57 58 59 60; do \
	  grep -q "output matches" $(BUILD)/llm/draft_$$m$$s.txt && echo "ok $$m $$s: `grep decode: $(BUILD)/llm/draft_$$m$$s.txt`" \
	  || { echo "FAIL $$m $$s"; bad=1; }; done; done; [ -z "$$bad" ]

# DRAM timing model: traffic patterns, every command checked against the timing rules
DRAM_KINDS := ddr4 ddr5 ddr4x32 ddr4x16
dram-test:
	@mkdir -p $(BUILD)/dram
	@$(VERILATOR) --binary $(VERILATOR_FLAGS) -Wno-BLKSEQ -O3 --top-module dram_tb --Mdir $(BUILD)/dram/obj tb/dram.sv tb/dram_tb.sv \
	  > $(BUILD)/dram/build.log 2>&1 || (tail -20 $(BUILD)/dram/build.log; exit 1)
	@for k in $(DRAM_KINDS); do ($(BUILD)/dram/obj/Vdram_tb +DRAM=$$k +DRAM_LOG=$(BUILD)/dram/$$k.log > $(BUILD)/dram/$$k.txt; \
	  $(PYTHON) scripts/dram_check.py $$k $(BUILD)/dram/$$k.log >> $(BUILD)/dram/$$k.txt) & done; wait; \
	for k in $(DRAM_KINDS); do echo "== $$k"; grep -v '^- ' $(BUILD)/dram/$$k.txt; \
	  grep -q "every rule holds" $(BUILD)/dram/$$k.txt || bad=1; done; [ -z "$$bad" ]

results:
	$(PYTHON) scripts/results.py

dram:
	$(PYTHON) scripts/dram.py

synth:
	$(PYTHON) scripts/synth.py

power:
	$(PYTHON) scripts/power/run.py

llm-sim: $(SIM_BIN) $(BUILD)/sw/$(LLM_ELF).hex $(LLM_IMG)
	$(SIM_BIN) $(MEM_ARGS) +HEX=$(BUILD)/sw/$(LLM_ELF).hex +IMAGE=$(LLM_IMG) +CONSOLE=$(BUILD)/llm/$(LLM_RUN).soc.out \
	  +MAX_CYCLES=$(MAX_CYCLES) +SEED=$(SEED) > $(BUILD)/llm/$(LLM_RUN).log || (tail -5 $(BUILD)/llm/$(LLM_RUN).log; exit 1)
	@grep -E "^(cycles=|DRAM)" $(BUILD)/llm/$(LLM_RUN).log
	$(PYTHON) scripts/llm_report.py $(BUILD)/llm/$(LLM_RUN).log $(BUILD)/llm/$(LLM_RUN).soc.out $(LLM_IMG:.img=.expected) \
	  $(if $(filter small%,$(LLM_MODEL)),,$(if $(filter smollm2%,$(LLM_MODEL)),models/$(LLM_MODEL)/tokenizer.json,models/tokenizer.bin))

clean:
	rm -rf $(BUILD) wave.vcd
