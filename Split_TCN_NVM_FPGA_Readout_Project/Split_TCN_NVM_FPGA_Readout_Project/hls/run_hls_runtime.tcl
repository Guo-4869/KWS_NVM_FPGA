open_project -reset fc_readout_runtime_hls
set_top fc_readout_runtime

add_files src/fc_readout_runtime.cpp -cflags "-I./include"
add_files -tb tb/tb_fc_runtime.cpp -cflags "-I./include"

open_solution -reset solution1
set_part {xc7z020clg400-1}
create_clock -period 12.5 -name default

csim_design
csynth_design
cosim_design -rtl verilog -tool xsim
export_design -format ip_catalog
exit
