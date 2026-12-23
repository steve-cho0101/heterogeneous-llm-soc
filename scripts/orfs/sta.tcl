# Timing of a synthesized block (typical corner, no wires), in the ORFS image:
#   BLOCK=vpu openroad -exit /work/scripts/orfs/sta.tcl
# After routing, ORFS reports it itself: reports/nangate45/<block>/base/6_finish.rpt
set d /work/build/orfs/$::env(BLOCK)/results/nangate45/$::env(BLOCK)/base
read_db $d/1_synth.odb
read_liberty /OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib
read_sdc $d/1_synth.sdc
report_clock_min_period
report_wns
report_checks -path_delay max -format end -group_path_count 1
