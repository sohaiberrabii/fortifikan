set PART "xc7a200t-fbg484-3"

if {$argc < 4} {
    puts "Usage: vivado -mode batch -source build_ooc.tcl -tclargs <name> <src> <top> <clk_period> \[<retiming 1|0>\]"
    exit 1
}

set NAME [lindex $argv 0]
set SRC  [lindex $argv 1]
set TOP  [lindex $argv 2]
set CLK_PERIOD [lindex $argv 3]
set RETIMING [expr {$argc > 4 ? [lindex $argv 4] : 1}]

create_project -name "${NAME}_ooc" -part $PART -in_memory

add_files -norecurse $SRC
set_property top $TOP [current_fileset]

# Clock constraint via XDC (must be before synth for timing-driven optimization)
set xdc_file "clock.xdc"
set fp [open $xdc_file w]
puts $fp "create_clock -name clk -period $CLK_PERIOD \[get_ports clk\]"
close $fp
read_xdc $xdc_file

if {$RETIMING} {
    synth_design -top $TOP -mode out_of_context -directive PerformanceOptimized -retiming
} else {
    synth_design -top $TOP -mode out_of_context -directive PerformanceOptimized
}

write_checkpoint -force post_synth.dcp
report_utilization -file post_synth_util.rpt
report_utilization -hierarchical -file post_synth_util_hier.rpt
report_timing_summary -file post_synth_timing.rpt

opt_design
place_design
route_design
phys_opt_design

report_utilization -file post_impl_util.rpt
report_utilization -hierarchical -file post_impl_util_hier.rpt
report_timing_summary -file post_impl_timing.rpt
report_power -file post_impl_power.rpt
write_checkpoint -force post_impl.dcp

close_project
