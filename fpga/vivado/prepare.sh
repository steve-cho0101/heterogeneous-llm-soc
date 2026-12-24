#!/bin/bash
# Lay out build/cl_soc the way AWS's build scripts expect a design: all sources
# in one design/ folder, their scripts linked. Run on the build server after
# `source hdk_setup.sh` in the AWS kit (fpga/README.md).
#   fpga/vivado/prepare.sh [SOC_DIV]     SoC clock = 1000 MHz / SOC_DIV (20.0: 50 MHz)
set -euo pipefail
DIV=${1:-20.0}
: "${HDK_SHELL_DIR:?source hdk_setup.sh in the AWS kit first}"
[[ $DIV =~ ^[0-9]+\.[05]$ ]] || { echo "SOC_DIV: a multiple of 0.5 with one decimal, such as 20.0" >&2; exit 1; }

cd "$(dirname "$0")/../.."
[ -f core/rtl/core_top.sv ] || { echo "core/ is empty: git submodule update --init" >&2; exit 1; }
CL=$PWD/build/cl_soc
mkdir -p "$CL/build"
rm -rf "$CL/design" "$CL/build/scripts" "$CL/build/constraints"    # keeps checkpoints and reports
mkdir -p "$CL/design" "$CL/build/scripts" "$CL/build/constraints"

find core/rtl rtl fpga/rtl -name '*.sv' ! -path 'core/rtl/soc/*' -exec cp {} "$CL/design" \;
cp fpga/rtl/*.vh "$CL/design"
sed -i.bak "s/parameter real SOC_DIV = 20.0/parameter real SOC_DIV = $DIV/" "$CL/design/cl_soc.sv"
rm "$CL/design/cl_soc.sv.bak"
grep -q "SOC_DIV = $DIV " "$CL/design/cl_soc.sv" || { echo "SOC_DIV not found in cl_soc.sv" >&2; exit 1; }

for f in aws_build_dcp_from_cl.py build_all.tcl build_level_1_cl.tcl encrypt.tcl; do
  ln -s "$HDK_SHELL_DIR/build/scripts/$f" "$CL/build/scripts/$f"
done
cp fpga/vivado/synth_cl_soc.tcl "$CL/build/scripts"
cp fpga/vivado/*.xdc "$CL/build/constraints"

echo "export CL_DIR=$CL"
