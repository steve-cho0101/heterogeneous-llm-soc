# The SoC's clock and its crossings. The clocks themselves are derived from
# clk_hbm_ref by Vivado (soc_clk.sv: an MMCM, then a switch between fast and half).
set main [get_clocks -of_objects [get_ports clk_main_a0]]
set fast [get_clocks -of_objects [get_pins u_clk/mmcm/CLKOUT0]]
set half [get_clocks -of_objects [get_pins u_clk/mmcm/CLKOUT1]]

# Only one of the two runs at a time
set_clock_groups -physically_exclusive -group $fast -group $half

# Every crossing is a synchronizer, a FIFO with gray pointers, or a value held
# while it is read. A FIFO needs its pointer bits less than a period apart, so
# the paths are bounded by clk_main's period instead of cut.
set_max_delay -datapath_only 4.0 -from $main -to $fast
set_max_delay -datapath_only 4.0 -from $main -to $half
set_max_delay -datapath_only 4.0 -from $fast -to $main
set_max_delay -datapath_only 4.0 -from $half -to $main

# The DDR controller's "ready", into a synchronizer
set_false_path -to [get_pins ready_1_reg/D]
