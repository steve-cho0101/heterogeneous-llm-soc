#!/bin/sh
# OpenROAD (Nangate45) on one block, in the ORFS Docker image (amd64; Rosetta on Apple silicon).
#   scripts/orfs/run.sh <block> <period ns> [target] [VERILOG_TOP_PARAMS]
#   scripts/orfs/run.sh core_top 7.5               # synth .. route .. GDS (about 75 min)
#   scripts/orfs/run.sh vpu 4.0 synth "MAX_N 64"   # synthesis only
# Results: build/orfs/<block>/{reports,logs,results}/nangate45/<block>/base
set -e
cd "$(dirname "$0")/../.."
block=$1; period=$2; target=${3:-}; params=${4:-}
python3 -c "import sys, pathlib; sys.path.insert(0, 'scripts'); import synth; \
synth.cs.rtl_files = synth.rtl_files; synth.cs.convert(pathlib.Path('build/synth/soc_orfs.v'))"
docker run --rm --platform linux/amd64 -v "$PWD":/work openroad/orfs:latest bash -c "
  cd /OpenROAD-flow-scripts && source env.sh >/dev/null && cd flow &&
  make DESIGN_CONFIG=/work/scripts/orfs/config.mk DESIGN_NAME=$block CLOCK_PERIOD=$period \
       ${params:+VERILOG_TOP_PARAMS=\"$params\"} WORK_HOME=/work/build/orfs/$block $target"
