# Synthesis with Synopsys Design Compiler on ST 28nm FD-SOI
#
# Usage:
#   PERIOD=1.0 DESIGN=PE SRC=pe.v dc_shell -f synth.tcl
#
# Env vars:
#   SRC     - Verilog source file (required)
#   DESIGN  - Top module name (required)
#   PERIOD  - Clock period in ns (default: 2.0)
#   LIB     - Standard-cell .db library (default: the path below)

set lib "/opt/PDK/st28fdsoi/C28SOI_SC_12_CORE_LL/5.1-05/libs/C28SOI_SC_12_CORE_LL_tt28_1.00V_0.00V_0.00V_0.00V_25C.db"
if {[info exists env(LIB)]} { set lib $env(LIB) }

if {![info exists env(SRC)]}    { error "SRC env var required" }
if {![info exists env(DESIGN)]} { error "DESIGN env var required" }

set src     $env(SRC)
set design  $env(DESIGN)

if {[info exists env(PERIOD)]} {
    set clk_period $env(PERIOD)
} else {
    set clk_period "2.0"
}

set synthdir "syn"
file mkdir $synthdir

set_svf -off
define_design_lib WORK -path ${synthdir}

set target_library $lib
set link_library $target_library

analyze -format verilog $src
elaborate $design
link

if {[get_ports clk] ne {}} {
    create_clock -period $clk_period [get_ports clk]
}

compile -map_effort medium
check_design

report_cell
report_area -hierarchy -nosplit > ${synthdir}/area.txt
report_timing -max_paths 5 -delay_type max -path full > ${synthdir}/timing.txt
report_power > ${synthdir}/power.txt

ungroup -all -flatten
write -f verilog -o ${synthdir}/${design}_gate.v
exit
