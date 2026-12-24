# Power of one netlist for a list of recorded activities, typical corner.
#   env: TOP NETLIST SAIFS (files) PERIOD (ns) [SPEF]
set pf /OpenROAD-flow-scripts/flow/platforms/nangate45
read_liberty $pf/lib/NangateOpenCellLibrary_typical.lib
read_lef $pf/lef/NangateOpenCellLibrary.tech.lef
read_lef $pf/lef/NangateOpenCellLibrary.macro.mod.lef
read_verilog $::env(NETLIST)
link_design $::env(TOP)
create_clock -name clk -period $::env(PERIOD) [get_ports clk]
if { [info exists ::env(SPEF)] } {
  set_propagated_clock [all_clocks]
  read_spef $::env(SPEF)
}
foreach s $::env(SAIFS) {
  puts "SAIF $s"
  read_saif -scope dut $s
  report_activity_annotation
  report_power -digits 4
}
