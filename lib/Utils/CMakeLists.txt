add_triton_library(TritonSharedUtils
  Utils.cpp

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRMemRefDialect
  MLIRTensorDialect
  TritonIR
)
