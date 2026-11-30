add_triton_library(CommonIRTransforms
  InferLayout.cpp
  LaneVectorize.cpp
  LowerStructs.cpp

  DEPENDS
  CommonIRTransformsPassIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRArithDialect
  CommonIRIR
  MLIRTransformUtils
  MLIRTransforms
  MLIRSCFToControlFlow
  MLIRTensorDialect
  TritonIR
)
