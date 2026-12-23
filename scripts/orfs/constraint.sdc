# One clock; inputs and outputs get 20% of the period
set period [expr {[info exists ::env(CLOCK_PERIOD)] ? $::env(CLOCK_PERIOD) : 4.0}]
create_clock -name clk -period $period [get_ports clk]
set_input_delay  [expr {0.2 * $period}] -clock clk [delete_from_list [all_inputs] [get_ports clk]]
set_output_delay [expr {0.2 * $period}] -clock clk [all_outputs]
