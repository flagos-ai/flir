//===-- CommonIROps.td - CommonIR operation definitions --------*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines all CommonIR operations. CommonIR ops explicitly encode memory
// hierarchy, engine binding, data layout, synchronization, and async compute —
// enabling deterministic 1:1 lowering to HIVM (Ascend NPU).
//
//===----------------------------------------------------------------------===//

#ifndef TILE_IR_OPS
#define TILE_IR_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"

include "triton/Dialect/Triton/IR/TritonTypes.td"
include "triton/Dialect/Triton/IR/TritonInterfaces.td"

include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.td"
include "mlir-ext/Dialect/CommonIR/IR/CommonIRAttrDefs.td"
include "mlir-ext/Dialect/CommonIR/IR/CommonIRTypes.td"

//===----------------------------------------------------------------------===//
// Index operand constraint
//===----------------------------------------------------------------------===//
// An index operand of tile.load / tile.store selecting a position in a
// tensor_view. A scalar `index` selects a contiguous tile coordinate; a
// rank-1 integer tensor supplies the per-lane coordinates of a gather_scatter
// view sparse dimension.
def CommonIR_ViewIndex : AnyTypeOf<[Index, I32, I64, RankedTensorOf<[Index, I32, I64]>]>;

//===----------------------------------------------------------------------===//
// Op Base
//===----------------------------------------------------------------------===//

class CommonIR_Op<string mnemonic, list<Trait> traits = []> :
    Op<CommonIR_Dialect, mnemonic, traits> {
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Memory Operations
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// tile.alloc — Allocate a buffer in a specific memory space
// ---------------------------------------------------------------------------
def CommonIR_AllocOp : CommonIR_Op<"alloc", []> {
  let summary = "Allocate a buffer in a specific memory space";
  let description = [{
    Allocates a buffer with given shape, dtype, and memory space attributes.
    Returns a !tile.buf value that can be used by copy/subview/cube_launch ops.

    Example:
    ```mlir
    %buf = tile.alloc {space=#tile.UB, shape=[128,128], dtype=f32,
                       policy=#tile.single_buffer, layout=#tile.nd,
                       lifetime="loop_carried"}
             : !tile.buf<[128,128], f32, #tile.UB>
    ```
  }];

  let arguments = (ins
    CommonIR_MemorySpace:$space,
    OptionalAttr<I64ArrayAttr>:$shape,
    OptionalAttr<TypeAttr>:$dtype,
    OptionalAttr<CommonIR_Policy>:$policy,
    OptionalAttr<CommonIR_Layout>:$layout,
    OptionalAttr<CommonIR_Lifetime>:$lifetime,
    OptionalAttr<StrAttr>:$comment
  );

  let results = (outs Res<CommonIR_BufType, "", [MemAlloc]>:$result);

  let assemblyFormat = "attr-dict `:` type($result)";
}

// ---------------------------------------------------------------------------
// tile.subview — Extract a sub-view (slice) from a buffer
// ---------------------------------------------------------------------------
def CommonIR_SubViewOp : CommonIR_Op<"subview", [Pure]> {
  let summary = "Extract a sub-view (slice) from a buffer";
  let description = [{
    Creates a zero-copy view into a portion of a buffer. Used for slot
    selection from multi-buffered buffers (e.g., ping-pong slot extraction).

    Example:
    ```mlir
    %slot = tile.subview %buf[%off, %c0, %c0] [1, 128, 128] [1, 1, 1]
              : !tile.buf<[2,128,128],f16,#tile.L0A> -> !tile.buf<[128,128],f16,#tile.L0A>
    ```
  }];

  let arguments = (ins
    CommonIR_BufType:$source,
    Variadic<Index>:$offsets,
    I64ArrayAttr:$sizes,
    I64ArrayAttr:$strides
  );

  let results = (outs CommonIR_BufType:$result);

  let assemblyFormat = [{
    $source `[` $offsets `]` `[` $sizes `]` `[` $strides `]`
    attr-dict `:` type($source) `->` type($result)
  }];
}

// ---------------------------------------------------------------------------
// tile.gm_offset — Compute global memory address with strides
// ---------------------------------------------------------------------------
def CommonIR_GmOffsetOp : CommonIR_Op<"gm_offset", [Pure, SameVariadicOperandSize]> {
  let summary = "Compute global memory offset with multi-dimensional strides";
  let description = [{
    Computes a GM pointer from a base pointer and multi-dimensional indices
    with explicit strides. Replaces raw pointer arithmetic. Each index is
    paired with a stride, so `indices` and `strides` must have the same arity.

    Example:
    ```mlir
    %off = tile.gm_offset %Q [%bz, %by, %row, %c0] strides [%sQb, %sQh, %sQs, %sQd]
             : !tt.ptr<f16> -> !tt.ptr<f16>
    ```
  }];

  let arguments = (ins
    TT_Ptr:$base,
    Variadic<Index>:$indices,
    Variadic<Index>:$strides
  );

  let results = (outs TT_Ptr:$result);

  let assemblyFormat = [{
    $base `[` $indices `]` `strides` `[` $strides `]` attr-dict
    `:` type($base) `->` type($result)
  }];
}

// ---------------------------------------------------------------------------
// tile.copy — Copy data between memory regions with layout conversion
// ---------------------------------------------------------------------------
def CommonIR_CopyOp : CommonIR_Op<"copy", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Copy data between memory regions with optional layout conversion";
  let description = [{
    Copies data from source to destination, optionally performing layout
    conversion (e.g., ND→NZ for Cube operands) and transpose. A pointer-tensor
    copy can supply a per-element i1 mask. A masked read fills excluded
    lanes with other (zero by default); a masked write leaves them untouched.

    Example:
    ```mlir
    tile.copy %src → %dst {engine=#tile.mte2, src_layout=#tile.nd,
               dst_layout=#tile.nz<16,16>, transpose=true}
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    AnyType:$dst,
    Variadic<TT_Tensor>:$predication,
    OptionalAttr<CommonIR_Engine>:$engine,
    OptionalAttr<CommonIR_Layout>:$src_layout,
    OptionalAttr<CommonIR_NZLayoutAttr>:$dst_nz_layout,
    OptionalAttr<UnitAttr>:$transpose,
    OptionalAttr<StrAttr>:$comment
  );

  // The trailing values are ordered as [mask, fill]; old generic IR with
  // just src and dst needs no operand-segment attribute.
  let extraClassDeclaration = [{
    ::mlir::Value getMask() {
      return getPredication().empty() ? ::mlir::Value() : getPredication().front();
    }
    ::mlir::Value getOther() {
      return getPredication().size() < 2 ? ::mlir::Value() : getPredication()[1];
    }
  }];
  // Keep builders for the original unpredicated operation source compatible.
  let builders = [OpBuilder<(ins "Value":$src, "Value":$dst,
      "EngineAttr":$engine, "LayoutAttr":$srcLayout, "NZLayoutAttr":$dstLayout,
      "UnitAttr":$transpose, "StringAttr":$comment), [{
    build($_builder, $_state, src, dst, ValueRange{}, engine, srcLayout,
          dstLayout, transpose, comment);
  }]>];

  let assemblyFormat = [{
    $src `->` $dst custom<CopyPredication>($predication, type($predication)) attr-dict `:` type($src) `,` type($dst)
  }];
}

// ---------------------------------------------------------------------------
// tile.load — Load data from GM to local memory
// ---------------------------------------------------------------------------
def CommonIR_LoadOp : CommonIR_Op<"load", [MemoryEffects<[MemRead]>]> {
  let summary = "Load data from global memory to local memory";
  let description = [{
    Loads a tensor from a GM pointer (or tensor_view with indices) into the
    specified destination memory space (typically UB for Vector compute).

    Examples:
    ```mlir
    // Pointer path:
    %t = tile.load %ptr {engine=#tile.mte2, dst_space=#tile.UB}
          : !tt.ptr<f32> -> !tile.tensor<[128,128],f32,#tile.UB>
    // TensorView path:
    %t = tile.load %view [%i0, %i1] : !tv.tensor_view<...> -> tensor<128x128xf16>
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    Variadic<CommonIR_ViewIndex>:$indices,
    OptionalAttr<CommonIR_Engine>:$engine,
    OptionalAttr<CommonIR_MemorySpace>:$dst_space
  );

  let results = (outs AnyTypeOf<[CommonIR_TensorType, AnyRankedTensor]>:$result);

  let hasCustomAssemblyFormat = 1;
}

// ---------------------------------------------------------------------------
// tile.store — Store data from local memory to GM
// ---------------------------------------------------------------------------
def CommonIR_StoreOp : CommonIR_Op<"store", [MemoryEffects<[MemWrite]>]> {
  let summary = "Store data from local memory to global memory";
  let description = [{
    Stores a tensor from local memory (e.g., UB) to a GM pointer (or
    tensor_view with indices) destination.

    Examples:
    ```mlir
    // Pointer path:
    tile.store %tensor → %ptr {engine=#tile.mte3, src_layout=#tile.nd,
               dst_layout=#tile.nd}
    // TensorView path:
    tile.store %tensor -> %view [%i0, %i1] : tensor<128x128xf16>, !tv.tensor_view<...>
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    AnyType:$dst,
    Variadic<CommonIR_ViewIndex>:$indices,
    OptionalAttr<CommonIR_Engine>:$engine,
    OptionalAttr<CommonIR_Layout>:$src_layout,
    OptionalAttr<CommonIR_Layout>:$dst_layout,
    OptionalAttr<StrAttr>:$comment,
    OptionalAttr<CommonIR_MemorySpace>:$src_space
  );

  let hasCustomAssemblyFormat = 1;
}

// ---------------------------------------------------------------------------
// tile.vec_fill — Fill a buffer with a scalar value (Vector engine)
// ---------------------------------------------------------------------------
def CommonIR_VecFillOp : CommonIR_Op<"vec_fill", [MemoryEffects<[MemWrite]>]> {
  let summary = "Fill a buffer with a scalar value on the Vector engine";
  let description = [{
    Initializes a buffer by broadcasting a scalar value. Typically used to
    reset running max/sum states or zero-fill accumulators.

    Example:
    ```mlir
    tile.vec_fill %buf, %ZERO_F32 {compute_unit=#tile.vector_core}
    ```
  }];

  let arguments = (ins
    AnyType:$buf,
    AnyType:$value,
    OptionalAttr<CommonIR_Engine>:$compute_unit
  );

  let assemblyFormat = "$buf `,` $value attr-dict `:` type($buf) `,` type($value)";
}

//===----------------------------------------------------------------------===//
// Compute Operations
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// tile.cube_launch — Async matrix multiply on Cube engine
// ---------------------------------------------------------------------------
def CommonIR_CubeLaunchOp : CommonIR_Op<"cube_launch", [MemoryEffects<[MemRead, MemWrite]>]> {
  let summary = "Launch a fused Cube matrix multiply";
  let description = [{
    Asynchronously launches a fused Cube matmul:
      - `a`/`b` are GM inputs, copied into `stage_a`/`stage_b` (L1) with an
        ND->NZ transfer (`hivm.hir.nd2nz`);
      - `acc` is the L0C accumulator;
      - `dst` is the GM output, drained through Fixpipe unless `skip_fixpipe`
        is set (used for K-loop accumulation).

    `offsets` are element offsets into the a/b/dst base buffers, and `lds` are
    the GM leading dimensions (row strides) of a/b/dst.  This lets a grid of
    programs and a K loop address arbitrary tiles without pointer arithmetic
    inside the TLE lowering.

    Example:
    ```mlir
    tile.cube_launch a(%A) b(%B) acc(%acc) stage_a(%a_l1) stage_b(%b_l1) dst(%C)
      offsets(%ao, %bo, %co) lds(%K, %N, %N)
      {transpose_b, init, skip_fixpipe}
      : (memref<?xf16, #hivm.address_space<gm>>, ..., index, ...)
    ```
  }];

  let arguments = (ins
    AnyType:$a,
    AnyType:$b,
    AnyType:$acc,
    AnyType:$stage_a,
    AnyType:$stage_b,
    AnyType:$dst,
    Index:$a_offset,
    Index:$b_offset,
    Index:$c_offset,
    Index:$lda,
    Index:$ldb,
    Index:$ldc,
    Index:$m_size,
    Index:$n_size,
    Index:$k_size,
    I1:$init,
    OptionalAttr<UnitAttr>:$transpose_a,
    OptionalAttr<UnitAttr>:$transpose_b,
    OptionalAttr<UnitAttr>:$skip_fixpipe,
    OptionalAttr<StrAttr>:$mma,
    OptionalAttr<StrAttr>:$comment
  );

  let assemblyFormat = [{
    `a` `(` $a `)` `b` `(` $b `)` `acc` `(` $acc `)`
    `stage_a` `(` $stage_a `)` `stage_b` `(` $stage_b `)` `dst` `(` $dst `)`
    `offsets` `(` $a_offset `,` $b_offset `,` $c_offset `)`
    `lds` `(` $lda `,` $ldb `,` $ldc `)`
    `sizes` `(` $m_size `,` $n_size `,` $k_size `)`
    `init` `(` $init `)`
    attr-dict `:` `(` type($a) `,` type($b) `,` type($acc) `,`
    type($stage_a) `,` type($stage_b) `,` type($dst) `,`
    type($a_offset) `,` type($b_offset) `,` type($c_offset) `,`
    type($lda) `,` type($ldb) `,` type($ldc) `,`
    type($m_size) `,` type($n_size) `,` type($k_size) `,` type($init) `)`
  }];
}

// ---------------------------------------------------------------------------
// tile.load_l1 — DMA a GM tile into an L1 staging buffer (ND -> NZ)
// ---------------------------------------------------------------------------
def CommonIR_LoadL1Op : CommonIR_Op<"load_l1", [MemoryEffects<[MemRead, MemWrite]>]> {
  let hasVerifier = 0;
  let summary = "Copy one TensorView tile from GM into an L1 staging buffer";
  let description = [{
    Explicit GM -> L1 stage of a decomposed Cube pipeline.  The source is a
    TensorView (partition encoding) and the destination is an L1
    `!tile.buf`; the copy is lowered to an ND->NZ transfer.

    Example:
    ```mlir
    tile.load_l1 %view[%pid_m, %k] -> %sa
      : !tv.tensor_view<...>, !tile.buf<[64, 64], f16, l1>
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    Variadic<Index>:$indices,
    CommonIR_BufType:$dst
  );

  let assemblyFormat = [{
    $src `[` $indices `]` `->` $dst attr-dict
    `:` type($src) `,` type($dst)
  }];
}

// ---------------------------------------------------------------------------
// tile.mmad — Accumulate one L1 x L1 tile product into L0C
// ---------------------------------------------------------------------------
def CommonIR_MmadOp : CommonIR_Op<"mmad", [MemoryEffects<[MemRead, MemWrite]>]> {
  let hasVerifier = 0;
  let summary = "Cube MMAD on explicit L1 staging buffers";
  let description = [{
    Decomposed Cube compute step.  `stage_a`/`stage_b` are L1 buffers holding
    fractal tiles, `acc` is the L0C accumulator.  `init` is a runtime i1:
    when set, the accumulator is cleared before the product is accumulated
    (`clear_accum=(k == 0)` in a K loop).  `real_m/k/n` carry the logical
    matrix sizes for boundary tiles.

    Example:
    ```mlir
    tile.mmad stage_a(%sa) stage_b(%sb) acc(%acc) init(%clear)
      real(%m, %k, %n) : (..., i1, index, index, index)
    ```
  }];

  let arguments = (ins
    CommonIR_BufType:$stage_a,
    CommonIR_BufType:$stage_b,
    AnyType:$acc,
    I1:$init,
    Index:$real_m,
    Index:$real_k,
    Index:$real_n,
    OptionalAttr<UnitAttr>:$transpose_a,
    OptionalAttr<UnitAttr>:$transpose_b
  );

  let results = (outs AnyType:$result);

  let assemblyFormat = [{
    `stage_a` `(` $stage_a `)` `stage_b` `(` $stage_b `)` `acc` `(` $acc `)`
    `init` `(` $init `)` `real` `(` $real_m `,` $real_k `,` $real_n `)`
    attr-dict `:` `(` type($stage_a) `,` type($stage_b) `,` type($acc) `,`
    type($init) `,` type($real_m) `,` type($real_k) `,` type($real_n) `)`
    `->` type($result)
  }];
}

// ---------------------------------------------------------------------------
// tile.fixpipe — Drain L0C to GM or UB
// ---------------------------------------------------------------------------
def CommonIR_FixpipeOp : CommonIR_Op<"fixpipe", [MemoryEffects<[MemRead, MemWrite]>]> {
  let hasVerifier = 0;
  let summary = "Drain the L0C accumulator through Fixpipe";
  let description = [{
    Explicit drain step.  `src` is either the L0C `!tile.buf` accumulator (the
    buffer form lets a post-loop drain read the final accumulator) or a tensor
    handle.  `dst` is a UB tile or a GM output addressed by `c_offset`/`ldc`.

    Example:
    ```mlir
    tile.fixpipe src(%acc) dst(%c_ub) offsets(%c0) lds(%n) {dma_mode = "nz2nd"}
      : (!tile.buf<[64,64], f32, l0c>, !tile.buf<[64,64], f16, ub>, index, index)
    ```
  }];

  let arguments = (ins
    AnyType:$src,
    AnyType:$dst,
    Index:$c_offset,
    Index:$ldc,
    OptionalAttr<StrAttr>:$dma_mode
  );

  let assemblyFormat = [{
    `src` `(` $src `)` `dst` `(` $dst `)`
    `offsets` `(` $c_offset `)` `lds` `(` $ldc `)` attr-dict
    `:` `(` type($src) `,` type($dst) `,` type($c_offset) `,` type($ldc) `)`
  }];
}

// ---------------------------------------------------------------------------
// tile.cube_wait — Wait for Cube async operation completion
// ---------------------------------------------------------------------------
def CommonIR_CubeWaitOp : CommonIR_Op<"cube_wait", []> {
  let summary = "Wait for a Cube async operation to complete";
  let description = [{
    Blocks until the Cube async operation identified by the token completes.
    Used to drain the pipeline after cube_launch.

    Example:
    ```mlir
    tile.cube_wait %token
    ```
  }];

  let arguments = (ins);

  let assemblyFormat = "attr-dict";
}

// ---------------------------------------------------------------------------
// tile.reduce — Reduce a tensor along an axis
// ---------------------------------------------------------------------------
def CommonIR_ReduceOp : CommonIR_Op<"reduce", [Pure]> {
  let summary = "Reduce a tensor along a specified axis";
  let description = [{
    Performs a reduction along a given axis using the specified arithmetic
    operation. The scope attribute specifies which engine performs the reduce.

    Example:
    ```mlir
    %res = tile.reduce %tensor {axis=1, op=@arith.maximumf, scope=#tile.vector}
             : !tile.tensor<[128,128],f32,#tile.UB> -> !tile.tensor<[128,1],f32,#tile.UB>
    ```
  }];

  let arguments = (ins
    CommonIR_TensorType:$src,
    I64Attr:$axis,
    FlatSymbolRefAttr:$op,
    OptionalAttr<CommonIR_Engine>:$scope
  );

  let results = (outs CommonIR_TensorType:$result);

  let assemblyFormat = [{
    $src attr-dict `:` type($src) `->` type($result)
  }];
}

// ---------------------------------------------------------------------------
// tile.elemwise — Element-wise operation
// ---------------------------------------------------------------------------
def CommonIR_ElemwiseOp : CommonIR_Op<"elemwise", [Pure]> {
  let summary = "Element-wise operation (math function applied to tensor)";
  let description = [{
    Applies an element-wise operation (e.g., @math.exp) to input tensors.
    The function symbol references an MLIR standard function.

    Example:
    ```mlir
    %res = tile.elemwise @math.exp(%arg)
    ```
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$func,
    Variadic<CommonIR_TensorType>:$inputs
  );

  let results = (outs CommonIR_TensorType:$result);

  let assemblyFormat = "$func `(` $inputs `)` attr-dict `:` functional-type($inputs, $result)";
}

// ---------------------------------------------------------------------------
// tile.broadcast — Broadcast a tensor to a larger shape
// ---------------------------------------------------------------------------
def CommonIR_BroadcastOp : CommonIR_Op<"broadcast", [Pure]> {
  let summary = "Broadcast a tensor to a larger shape along an axis";
  let description = [{
    Broadcasts a tensor along a specified axis to match a target shape.
    Used to expand (e.g., [128,1] → [128,128]) for element-wise operations.

    Example:
    ```mlir
    %bc = tile.broadcast %tensor {axis=1, shape=[128,128]}
            : !tile.tensor<[128,1],f32,#tile.UB> -> !tile.tensor<[128,128],f32,#tile.UB>
    ```
  }];

  let arguments = (ins
    CommonIR_TensorType:$src,
    I64Attr:$axis,
    I64ArrayAttr:$shape
  );

  let results = (outs CommonIR_TensorType:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

// ---------------------------------------------------------------------------
// tile.cast — Type conversion (e.g., f32 → f16)
// ---------------------------------------------------------------------------
def CommonIR_CastOp : CommonIR_Op<"cast", [Pure]> {
  let summary = "Type conversion between element types";
  let description = [{
    Converts element types of a tensor (e.g., f32 → f16 for GM write).

    Example:
    ```mlir
    %f16 = tile.cast %f32 : !tile.tensor<[128,128],f32,#tile.UB>
               -> !tile.tensor<[128,128],f16,#tile.UB>
    ```
  }];

  let arguments = (ins
    CommonIR_TensorType:$src
  );

  let results = (outs CommonIR_TensorType:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

//===----------------------------------------------------------------------===//
// Tensor Conversion Operations
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// tile.to_tensor — Convert a buffer to an immutable tensor view
// ---------------------------------------------------------------------------
def CommonIR_ToTensorOp : CommonIR_Op<"to_tensor", [MemoryEffects<[MemRead]>]> {
  let summary = "Convert a buffer to a ranked tensor value";
  let description = [{
    Materializes a buffer as a standard ranked tensor so it can feed Triton
    compute ops (tt.dot, arith.*, math.*, reduce, ...). The result is a builtin
    RankedTensorType for computation. With a storage descriptor result, the
    operation exposes the same backing allocation for address-taking and
    aliases. The latter form must not materialize the buffer contents.

    Example:
    ```mlir
    %t = tile.to_tensor %buf : !tile.buf<[128,128],f16,l0a> -> tensor<128x128xf16>
    ```
  }];

  let arguments = (ins
    CommonIR_BufType:$src
  );

  // A storage view is a ranked memory descriptor with the source shape and
  // element type. A ranked tensor result still materializes the element values.
  let results = (outs AnyTypeOf<[TT_Tensor, Type<CPred<
    "::llvm::isa<::mlir::ShapedType>($_self) && "
    "!::llvm::isa<::mlir::TensorType, ::mlir::VectorType>($_self)">,
    "storage descriptor">], "ranked tensor or storage descriptor",
    "::mlir::ShapedType">:$result);

  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($result)";
}

// ---------------------------------------------------------------------------
// tile.store_tensor — Store a tensor into a buffer
// ---------------------------------------------------------------------------
def CommonIR_StoreTensorOp : CommonIR_Op<"store_tensor", [MemoryEffects<[MemWrite]>]> {
  let summary = "Store a tensor value into a buffer";
  let description = [{
    Writes a tensor value back into a mutable buffer. Inverse of
    tile.to_tensor.

    Example:
    ```mlir
    tile.store_tensor %tensor → %buf : !tile.tensor<[128,128],f32,#tile.UB>
    ```
  }];

  let arguments = (ins
    AnyTypeOf<[CommonIR_TensorType, AnyRankedTensor]>:$src,
    CommonIR_BufType:$dst
  );

  let assemblyFormat = "$src `->` $dst attr-dict `:` type($src) `,` type($dst)";
}

//===----------------------------------------------------------------------===//
// Synchronization Operations
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// tile.set_flag — Set a cross-engine synchronization flag
// ---------------------------------------------------------------------------
def CommonIR_SetFlagOp : CommonIR_Op<"set_flag", []> {
  let summary = "Set a cross-engine synchronization flag";
  let description = [{
    Signals that a producer pipe has completed its work, enabling the
    consumer pipe to proceed. Maps to AscendC SetFlag<HardEvent::X>().

    Example:
    ```mlir
    tile.set_flag [producer=PIPE_MTE3, consumer=PIPE_MTE2, event=EVENT_ID2]
    ```
  }];

  let arguments = (ins
    CommonIR_Pipe:$producer,
    CommonIR_Pipe:$consumer,
    CommonIR_EventID:$event
  );

  let assemblyFormat = [{
    `[` $producer `,` $consumer `,` $event `]` attr-dict
  }];
}

// ---------------------------------------------------------------------------
// tile.wait_flag — Wait for a cross-engine synchronization flag
// ---------------------------------------------------------------------------
def CommonIR_WaitFlagOp : CommonIR_Op<"wait_flag", []> {
  let summary = "Wait for a cross-engine synchronization flag";
  let description = [{
    Blocks until the specified producer pipe has set the event flag.
    Maps to AscendC WaitFlag<HardEvent::X>().

    Example:
    ```mlir
    tile.wait_flag [producer=PIPE_MTE2, consumer=PIPE_V, event=EVENT_ID3]
    ```
  }];

  let arguments = (ins
    CommonIR_Pipe:$producer,
    CommonIR_Pipe:$consumer,
    CommonIR_EventID:$event
  );

  let assemblyFormat = [{
    `[` $producer `,` $consumer `,` $event `]` attr-dict
  }];
}

// ---------------------------------------------------------------------------
// tile.pipe_barrier — Intra-engine pipeline barrier
// ---------------------------------------------------------------------------
def CommonIR_PipeBarrierOp : CommonIR_Op<"pipe_barrier", []> {
  let summary = "Intra-engine pipeline barrier (RAW hazard)";
  let description = [{
    Inserts a barrier within a single pipe/engine to ensure read-after-write
    hazards are resolved. Maps to AscendC PipeBarrier<PIPE_X>().

    Example:
    ```mlir
    tile.pipe_barrier [PIPE_V]
    ```
  }];

  let arguments = (ins
    CommonIR_Pipe:$pipe
  );

  let assemblyFormat = "`[` $pipe `]` attr-dict";
}

//===----------------------------------------------------------------------===//
// Tensor Layout
//===----------------------------------------------------------------------===//

def CommonIR_SetLayoutOp
    : CommonIR_Op<"set_layout", [Pure, SameOperandsAndResultShape,
                                SameOperandsAndResultElementType]> {
  let summary = "Require a layout for a tensor value";
  let description = [{
    Returns the same logical tensor with an explicit layout requirement.
    Shape and element type are unchanged. The layout is carried as an
    attribute; the tensor types may remain unencoded before layout assignment.

    Layout assignment uses the result as an anchor and may propagate the
    requirement to surrounding operations. If the source cannot adopt that
    layout, lowering must materialize a conversion. The target interprets and
    validates the layout attribute; CommonIR does not prescribe its format.
  }];

  let arguments = (ins TT_Tensor:$source, AnyAttr:$layout);
  let results = (outs TT_Tensor:$result);
  let hasVerifier = 0;
  let assemblyFormat = "$source attr-dict `:` type($source) `->` type($result)";
}

#endif // TILE_IR_OPS
