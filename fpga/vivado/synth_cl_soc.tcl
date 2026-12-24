# synth_cl_soc.tcl - synthesis, sourced by AWS's build_all.tcl

source ${HDK_SHELL_DIR}/build/scripts/synth_cl_header.tcl

print "Reading the SoC"
set pkgs {}
foreach p {core_pkg soc_pkg f2_pkg} { lappend pkgs ${src_post_enc_dir}/$p.sv }
read_verilog -sv $pkgs
foreach f [lsort [glob ${src_post_enc_dir}/*.sv]] {
  if {[lsearch -exact $pkgs $f] < 0} { read_verilog -sv $f }
}

print "Reading the DDR controller"
read_ip ${HDK_IP_SRC_DIR}/cl_ddr4/cl_ddr4.xci

print "Reading constraints"
read_xdc [list ${constraints_dir}/cl_synth_user.xdc ${constraints_dir}/cl_timing_user.xdc]
set_property PROCESSING_ORDER LATE [get_files cl_synth_user.xdc]
set_property PROCESSING_ORDER LATE [get_files cl_timing_user.xdc]

print "Synthesizing ${CL}"
update_compile_order -fileset sources_1
synth_design -mode out_of_context \
             -top ${CL} \
             -verilog_define XSDB_SLV_DIS \
             -part ${DEVICE_TYPE} \
             -keep_equivalent_registers

# What decides whether place and route is worth its hours (fpga/README.md)
print "Writing synthesis reports"
set rpt ${reports_dir}/${CL}.${TAG}.post_synth
report_utilization -hierarchical -hierarchical_depth 5 -file ${rpt}_util.rpt
report_clocks -file ${rpt}_clocks.rpt
report_timing_summary -max_paths 5 -file ${rpt}_timing.rpt
report_cdc -details -file ${rpt}_cdc.rpt
report_exceptions -file ${rpt}_exceptions.rpt

source ${HDK_SHELL_DIR}/build/scripts/synth_cl_footer.tcl
