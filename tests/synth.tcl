set top $::env(TOP)
set source [file normalize [file dirname [info script]]/../out/designs/$top/kernel.cpp]
if {![file exists $source]} {error "Unknown kernel $top"}
open_project -reset build/$top
set_top $top
add_files $source
open_solution -reset solution
set_part $::env(PART)
create_clock -period $::env(CLOCK_NS)
csynth_design
exit
