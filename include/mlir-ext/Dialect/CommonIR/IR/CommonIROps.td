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
def CommonIR_ViewIndex : AnyTypeOf<[Index, RankedTensorOf<[Index, I32, I64]>]>;

//===----------------------------------------------------------------------===//
// Op Base
//===----------------------------------------------------------------------===//

class CommonIR_Op<string mnemonic, list<Trait> traits = []> :
    Op<CommonIR_Dialect, mnemonic, traits> {
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// Vector-register access: tile.vload / tile.vstore
//===----------------------------------------------------------------------===//
//
// These two ops are the only way data crosses between UB and a vector register
// inside a SIMD region; everything in between is ordinary tensor/vector IR.
//
// The tensor is a *logical* view of one register's worth of elements: its shape
// must equal the buffer tile's shape and its total bits must fit one register
// (2048). Sub-register tiles are legal -- the tensor type bounds the lanes that
// are meaningful, and the backend masks the rest -- but a bigger tile must be
// expressed as a loop over subviews.
//
// `dist` is an optional *hint* naming the hardware distribution to force, for
// benchmarking against the vendor frontend and for the cases the intent is not
// recoverable from the shapes. The names are the Ascend SIMD contract; flir
// carries them as strings to avoid a target header dependency, and validates
// them here against separate load/store whitelists. Keep those lists in sync
// with HIVMAVE's LoadDist/StoreDist when the target enum changes.
//
// Both ops accept an optional `index` (one index per result/value lane, with
// the same shape as the tile) for gather/scatter; `vstore` also accepts an
// optional `mask` with one i1 lane per value lane. A plain load has no mask
// because the backend does not zero inactive lanes for a rank-1 masked read --
// it pushes the mask into the consumers -- so masking belongs on the store or
// on tl.where.

def CommonIR_VLoadOp : CommonIR_Op<"vload"> {
  let summary = "Read a UB tile into a vector register inside a SIMD region";
  let description = [{
    With `index`, the read is a gather: index lane i selects the element of the
    tile that lands in lane i, so one index per result lane and the tile is not
    read contiguously. The index tensor has the same shape as the result and is
    i32 (i16 is also accepted for 16-bit data).

    Example:
    ```mlir
    %v = tile.vload %tile : !tile.buf<[64], f32, ub> -> tensor<64xf32>
    %g = tile.vload %tile[%idx] : ..., tensor<64xi32> -> tensor<64xf32>
    ```
  }];
  let arguments = (ins
    Arg<CommonIR_BufType, "source", [MemRead]>:$src,
    Optional<RankedTensorOf<[I32, I16]>>:$index,
    OptionalAttr<StrAttr>:$dist
  );
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$src (`[` $index^ `]`)? attr-dict `:` type($src) (`,` type($index)^)? `->` type($result)";
  // `dist` is optional in the IR but ODS still requires it in the generated
  // builders; keep the common "no hint" call site a two-argument call.
  let builders = [
    OpBuilder<(ins "::mlir::Type":$result, "::mlir::Value":$src), [{
      build($_builder, $_state, result, src, /*index=*/::mlir::Value{},
            ::mlir::StringAttr{});
    }]>
  ];
}

def CommonIR_VStoreOp : CommonIR_Op<"vstore", [AttrSizedOperandSegments]> {
  let summary = "Write a vector register into a UB tile inside a SIMD region";
  let description = [{
    An optional `mask` writes only the active lanes, which is how a tail is
    stored: the mask has one predicate lane per tile lane, so it is the same
    shape as the value.

    An optional `index` makes the store a scatter: value lane i is written to
    element index[i] of the tile, so there is one index per value lane; the index
    tensor has the same shape as the value. Scatter currently requires 32-bit
    value elements and i32 indices; the scalar store form takes no index.

    Example:
    ```mlir
    tile.vstore %tile, %v : !tile.buf<[64], f32, ub>, tensor<64xf32>
    tile.vstore %tile, %v mask %m : ..., tensor<64xf32>, tensor<64xi1>
    tile.vstore %tile, %v [%idx] : ..., tensor<64xf32>, tensor<64xi32>
    tile.vstore %lane, %s : !tile.buf<[1], f32, ub>, f32
    tile.vstore %lane2, %s : !tile.buf<[1,1], f32, ub>, f32
    ```
  }];
  let arguments = (ins
    Arg<CommonIR_BufType, "destination", [MemWrite]>:$dst,
    // A tensor matching the tile, or a scalar for a static one-element tile
    // (any shape with one element, e.g. [1] or [1,1]): the latter is a whole-tile
    // reduction stored back, and is what makes ONEPT expressible.
    AnyType:$value,
    Optional<RankedTensorOf<[I32, I16]>>:$index,
    Optional<RankedTensorOf<[I1]>>:$mask,
    OptionalAttr<StrAttr>:$dist
  );
  let assemblyFormat = "$dst `,` $value (`[` $index^ `]`)? (`mask` $mask^)? attr-dict `:` type($dst) `,` type($value) (`[` type($index)^ `]`)? (`mask` type($mask)^)?";
  // See VLoadOp: keep the no-index, no-mask, no-hint call site a two-argument call.
  let builders = [
    OpBuilder<(ins "::mlir::Value":$dst, "::mlir::Value":$value), [{
      build($_builder, $_state, dst, value, /*index=*/::mlir::Value{},
            /*mask=*/::mlir::Value{}, ::mlir::StringAttr{});
    }]>
  ];
}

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
  let summary = "Launch async matrix multiply on the Cube engine";
  let description = [{
    Asynchronously launches a matrix multiplication on the Cube engine.
    The operands a/b are from L1, acc from L0C, stage_a/stage_b from L0A/L0B
    (data staging), and dst is the GM output pointer.

    Returns a token that can be used with tile.cube_wait to synchronize.

    Example:
    ```mlir
    tile.cube_launch a(%q_l1) b(%k_l1) acc(%l0c0)
      stage_a(%l0a0) stage_b(%l0b0) dst(%m1_slot)
      {transpose_b=true, init=true, mma="128x128x128_f32_f16_f16"}
      : (!tile.buf<...>, !tile.buf<...>, ..., !tt.ptr<f32>)
    ```
  }];

  let arguments = (ins
    AnyType:$a,
    AnyType:$b,
    AnyType:$acc,
    AnyType:$stage_a,
    AnyType:$stage_b,
    TT_Ptr:$dst,
    OptionalAttr<UnitAttr>:$transpose_a,
    OptionalAttr<UnitAttr>:$transpose_b,
    OptionalAttr<UnitAttr>:$init,
    OptionalAttr<StrAttr>:$mma,
    OptionalAttr<StrAttr>:$comment
  );

  let assemblyFormat = [{
    `a` `(` $a `)` `b` `(` $b `)` `acc` `(` $acc `)`
    `stage_a` `(` $stage_a `)` `stage_b` `(` $stage_b `)` `dst` `(` $dst `)`
    attr-dict `:` `(` type($a) `,` type($b) `,` type($acc) `,`
    type($stage_a) `,` type($stage_b) `,` type($dst) `)`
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
