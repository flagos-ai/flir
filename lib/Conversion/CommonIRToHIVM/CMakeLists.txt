# CommonIRToHIVM is Ascend-specific (it lowers CommonIR to HIVM) and is only
# added by the Ascend backend's CMake, not by FLIR's own build.
add_triton_library(CommonIRToHIVM
  CommonIRToHIVM.cpp
  ReduceSumStrengthPass.cpp
  AscendTritonToLinalgHooks.cpp

  DEPENDS
  CommonIRToHIVMConversionPassIncGen

  LINK_LIBS PUBLIC
  CommonIRIR
  BiShengIRHIVMDialect
  BiShengIRScopeDialect
  TritonAscendIR
  TritonToLinalgGeneric
  MLIRIR
  MLIRPass
  MLIRTransforms
  MLIRSupport
  TritonIR
  MLIRMemRefDialect
  MLIRTensorDialect
  MLIRBufferizationDialect
  MLIRArithDialect
)
