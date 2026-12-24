// PCIe ids of the image, read by AWS's build scripts. 1D0F (Amazon) with
// device F000-F0FF is what they allow for a design without its own vendor id.
`ifndef CL_ID_DEFINES
`define CL_ID_DEFINES
  `define CL_SH_ID0 32'hF010_1D0F
  `define CL_SH_ID1 32'h1D51_FEDC
`endif
