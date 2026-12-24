# The DDR pins are on the top die (SLR2): keep the controller there, as AWS's
# examples do. The placer decides the rest.
create_pblock pblock_CL_SLR2
resize_pblock pblock_CL_SLR2 -add {CLOCKREGION_X0Y8:CLOCKREGION_X7Y11}
set_property parent pblock_CL [get_pblocks pblock_CL_SLR2]
add_cells_to_pblock pblock_CL_SLR2 [get_cells WRAPPER/CL/SH_DDR]
