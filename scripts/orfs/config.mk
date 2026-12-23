# OpenROAD-flow-scripts config for one block; run with scripts/orfs/run.sh
export PLATFORM      = nangate45
export DESIGN_NAME   ?= core_top
export DESIGN_NICKNAME = $(DESIGN_NAME)
export VERILOG_FILES = /work/build/synth/soc_orfs.v
export SDC_FILE      = /work/scripts/orfs/constraint.sdc
export CLOCK_PERIOD  ?= 4.0
export SYNTH_HIERARCHICAL = 0
export SYNTH_MEMORY_MAX_BITS = 131072
export CORE_UTILIZATION ?= 40
export PLACE_DENSITY ?= 0.55
