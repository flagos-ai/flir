//===----------------------------------------------------------------------===//
//
// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.
//
//===----------------------------------------------------------------------===//

#include "../RegisterTritonSharedDialects.h"

#ifdef FLIR_BUILD_INCUBATED
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#endif
#include "mlir/Tools/mlir-opt/MlirOptMain.h"

int main(int argc, char **argv) {
  mlir::DialectRegistry registry;
  registerTritonSharedDialects(registry);
#ifdef FLIR_BUILD_INCUBATED
  registry.insert<mlir::triton::tile::CommonIRDialect>();
#endif

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "Triton-Shared test driver\n", registry));
}
