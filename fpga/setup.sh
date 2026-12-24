#!/bin/sh
# Fetch the parts of the AWS F2 kit the simulation needs into build/aws-fpga
# (Amazon Software License: not copied into this repo). On AWS, clone the whole
# kit at the same commit instead (fpga/README.md).
set -e
REV=c067141
DIR=${1:-build/aws-fpga}
[ -f "$DIR/hdk/common/shell_stable/design/interfaces/cl_ports.vh" ] && exit 0
rm -rf "$DIR"
mkdir -p "$(dirname "$DIR")"
git clone -q --filter=blob:none --no-checkout https://github.com/aws/aws-fpga.git "$DIR"
cd "$DIR"
git sparse-checkout set --no-cone '/hdk/common/shell_stable/design/interfaces/*' '/sdk/userspace/include/*'
git checkout -q "$REV"
