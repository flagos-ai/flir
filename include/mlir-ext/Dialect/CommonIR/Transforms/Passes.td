#ifndef TILE_IR_TRANSFORMS_PASSES
#define TILE_IR_TRANSFORMS_PASSES

include "mlir/Pass/PassBase.td"

def CommonIRInferLayout : Pass<"tile-infer-layout", "mlir::ModuleOp"> {
  let summary = "Infer default CommonIR layout attributes";
  let description = [{
    Fills missing CommonIR layout attributes with a conservative ND layout.
    More target-specific layouts, such as GPU shared-memory swizzles or dot
    operand layouts, can be refined by later target-aware passes.
  }];
  let constructor = "mlir::triton::tile::createCommonIRInferLayoutPass()";
}

def TileLowerStructs : Pass<"tile-lower-structs", "mlir::ModuleOp"> {
  let summary = "Lower custom struct/array types to byte-offset pointer arithmetic";

  let description = [{
    Rewrites `tile.struct_gep` / `tile.array_gep` into byte-offset address
    arithmetic (`tt.ptr_to_int` + `arith.addi`/`arith.muli` + `tt.int_to_ptr`)
    and rewrites pointer types whose pointee is a `!tile.struct`/`!tile.array`
    into opaque byte pointers, so that no custom aggregate type reaches a
    backend.

    Custom aggregates are accepted in global memory only: the field address is
    an absolute one, so a pointer in any other address space is rejected with a
    diagnostic instead of being silently lowered to a global access.
  }];

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::triton::TritonDialect"
  ];
}

def TritonLaneVectorize : Pass<"triton-lane-vectorize", "mlir::ModuleOp"> {
  let summary = "Recognize lane-parallel tensor update patterns";
  let description = [{
    This pass recognizes groups of Triton tensors that represent independent
    lanes of the same computation and packs them into a single tensor with a
    synthesized leading lane dimension (Superword Level Parallelism). It is
    the TTIR implementation in lib/Dialect/CommonIR/Transforms/LaneVectorize.cpp.

    Example (2 lanes of tensor<4xf32>):

    ```
    %0:2 = scf.for %iv = %lb to %ub step %step
             iter_args(%lane0 = %arg0, %lane1 = %arg1)
             -> (tensor<4xf32>, tensor<4xf32>) {
      %r0 = arith.addf %lane0, %y0 : tensor<4xf32>
      %r1 = arith.addf %lane1, %y1 : tensor<4xf32>
      scf.yield %r0, %r1 : tensor<4xf32>, tensor<4xf32>
    }
    ```

    becomes

    ```
    %pinit = tensor.concat dim(0)
               (tensor.reshape %arg0 -> 1x4), (tensor.reshape %arg1 -> 1x4)
               : (tensor<1x4xf32>, tensor<1x4xf32>) -> tensor<2x4xf32>
    %0 = scf.for %iv = %lb to %ub step %step
           iter_args(%p = %pinit) -> (tensor<2x4xf32>) {
      %yb = tt.broadcast ... : tensor<2x4xf32>
      %rp = arith.addf %p, %yb : tensor<2x4xf32>
      scf.yield %rp : tensor<2x4xf32>
    }
    ```

    Loop mode packs the same-typed tensor iter_args of an scf.for and replays
    its body once.

    Matching is structural rather than semantic: an operation is lifted when
    each of its per-lane instances computes the same math and its operands are
    either already packed or lane-invariant. Associative combines across the
    lanes (for example an add tree over all lanes) are recognized as reductions
    over the lane axis. Any operation whose packed form is mathematically
    equivalent is allowed; no semantic pattern is hard-coded.

    Effectful ops (loads/stores/copies/barriers), pointer/buffer/memref/token
    types, arith.select and tt.reshape with allow_reorder are deliberately NOT
    packed. See the file header for the rationale.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::scf::SCFDialect",
                           "mlir::tensor::TensorDialect",
                           "mlir::triton::TritonDialect"];
}

#endif // TILE_IR_TRANSFORMS_PASSES
