//===- CommonIROps.cpp - CommonIR operation implementations -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements CommonIR operations with their verification logic.
//
//===----------------------------------------------------------------------===//

#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/StringRef.h"
#include <cstdint>

using namespace mlir;
using namespace mlir::triton::tile;

//===----------------------------------------------------------------------===//
// VLoadOp / VStoreOp
//===----------------------------------------------------------------------===//

/// Total bits of one SIMD vector register. Duplicated here on purpose: flir is
/// target-neutral and must not depend on the Ascend dialect.
static constexpr int64_t kVectorRegisterBits = 2048;

/// Distributions the Ascend lowering may be asked to force. Kept as strings so
/// this dialect does not mirror the target's enum; the lowering rejects the rest
/// and owns the semantics. A load distribution is only meaningful on a load and
/// a store distribution only on a store, so the two sets are checked separately.
static bool isKnownLoadDist(StringRef dist) {
  static constexpr StringLiteral kDists[] = {
      "NORM",      "BRC_B8",     "BRC_B16",    "BRC_B32",    "BRC_B64",
      "E2B_B16",   "E2B_B32",    "BLK",        "UNPK_B8",    "UNPK_B16",
      "UNPK_B32",  "UNPK4_B8",
      "BDINTLV",   "SPLT2CHN_B8", "SPLT2CHN_B16", "SPLT4CHN_B8",
      "US",        "DS",         "US_B8",      "US_B16",     "DS_B8",
      "DS_B16",    "PK",
  };
  return llvm::any_of(kDists, [&](StringLiteral known) { return known == dist; });
}

/// AVE's deinterleaving loads produce two destination registers, which the
/// current single-result hint path cannot represent yet.
static bool isMultiResultLoadDist(StringRef dist) {
  return dist == "DINTLV_B8" || dist == "DINTLV_B16" || dist == "DINTLV_B32";
}

static bool isKnownStoreDist(StringRef dist) {
  static constexpr StringLiteral kDists[] = {
      "NORM_B8",    "NORM_B16",   "NORM_B32",   "NORM_B64",   "ONEPT_B8",
      "ONEPT_B16",  "ONEPT_B32",  "ONEPT_B64",  "PK_B16",     "PK_B32",
      "PK_B64",     "PK4_B32",    "INTLV_B8",   "INTLV_B16",  "INTLV_B32",
      "MRG4CHN_B8", "MRG2CHN_B8", "MRG2CHN_B16",
  };
  return llvm::any_of(kDists, [&](StringLiteral known) { return known == dist; });
}

static LogicalResult verifyDist(Operation *op, StringAttr dist, bool isLoad) {
  if (!dist)
    return success();
  StringRef value = dist.getValue();
  if (isLoad && isMultiResultLoadDist(value))
    return op->emitOpError()
           << "dist hint '" << value
           << "' is a two-register deinterleaving load and is not supported by "
              "the single-result hint path";
  bool known = isLoad ? isKnownLoadDist(value) : isKnownStoreDist(value);
  if (known)
    return success();
  bool otherSide =
      isLoad ? isKnownStoreDist(value)
             : (isKnownLoadDist(value) || isMultiResultLoadDist(value));
  if (otherSide)
    return op->emitOpError()
           << "unknown dist hint '" << value << "' for "
           << (isLoad ? "tile.vload" : "tile.vstore")
           << "; it is a " << (isLoad ? "store" : "load")
           << " distribution, not a " << (isLoad ? "load" : "store")
           << " distribution";
  return op->emitOpError() << "unknown dist hint '" << value << "' for "
                           << (isLoad ? "tile.vload" : "tile.vstore");
}

static bool isPredicateTile(BufType buffer) {
  return buffer.getElementType().isInteger(1);
}

static bool isPredicateUBBuffer(Value value) {
  if (auto buffer = dyn_cast<BufType>(value.getType()))
    return buffer.getMemorySpace() == MemorySpace::UB &&
           isPredicateTile(buffer);
  if (auto tensor =
          dyn_cast<mlir::triton::tile::TensorType>(value.getType()))
    return tensor.getMemorySpace() == MemorySpace::UB &&
           tensor.getElementType().isInteger(1);
  return false;
}

static LogicalResult rejectPredicateBufferAccess(Operation *op, Value value,
                                                 StringRef role) {
  if (!isPredicateUBBuffer(value))
    return success();
  return op->emitOpError()
         << role
         << " cannot use a predicate (i1) UB buffer: predicate buffers are "
            "bit-packed and may only be accessed with tile.vload/tile.vstore, "
            "tile.alloc, and tile.subview";
}

static LogicalResult verifyVregAccess(Operation *op, BufType buffer,
                                      RankedTensorType tensor) {
  if (buffer.getMemorySpace() != MemorySpace::UB)
    return op->emitOpError("requires a UB buffer");
  if (buffer.getShape().empty() || tensor.getRank() == 0)
    return op->emitOpError("requires a rank >= 1 tile");
  if (llvm::any_of(buffer.getShape(),
                   [](int64_t dim) { return dim <= 0; }))
    return op->emitOpError("requires a non-empty tile (positive dimensions)");
  if (!tensor.hasStaticShape() || buffer.getShape() != tensor.getShape() ||
      buffer.getElementType() != tensor.getElementType())
    return op->emitOpError("expected a static tensor matching the buffer tile's "
                           "shape and element type");
  if (isPredicateTile(buffer)) {
    if (buffer.getShape().size() != 1)
      return op->emitOpError("predicate tiles must be rank-1");
    int64_t lanes = buffer.getShape()[0];
    if (lanes != 64 && lanes != 128 && lanes != 256)
      return op->emitOpError()
             << "predicate tile must have 64, 128, or 256 elements "
                "(pb32/pb16/pb8), got "
             << lanes;
  }
  int64_t bits = tensor.getNumElements() * tensor.getElementTypeBitWidth();
  if (bits > kVectorRegisterBits)
    return op->emitOpError() << "tile is " << bits << " bits, but one SIMD "
                             << "register holds " << kVectorRegisterBits
                             << "; write a loop over smaller subviews";
  return success();
}

/// An index is a per-lane coordinate vector, so it carries exactly the shape of
/// the result/value tensor. Matching the mask rule here catches a transposed
/// index tensor before it reaches the target lowering.
static LogicalResult verifyIndex(Operation *op, Value index,
                                 ArrayRef<int64_t> shape, StringRef role,
                                 bool allowI16) {
  auto indexType = dyn_cast<RankedTensorType>(index.getType());
  if (!indexType || !indexType.hasStaticShape() ||
      indexType.getShape() != shape)
    return op->emitOpError() << "expects one " << role
                             << " index per lane with the tile's shape";
  bool ok = indexType.getElementType().isInteger(32) ||
            (allowI16 && indexType.getElementType().isInteger(16));
  if (!ok)
    return op->emitOpError()
           << "expects " << (allowI16 ? "16- or 32-bit " : "32-bit ") << role
           << " indices";
  if (indexType.getNumElements() * indexType.getElementTypeBitWidth() >
      kVectorRegisterBits)
    return op->emitOpError() << "index vector is larger than one SIMD register";
  return success();
}

/// The scalar store is the ONEPT form. Its destination still goes through the
/// UB/static/width rules; only the value is a scalar instead of a tensor. Any
/// static one-element tile shape is accepted (`[1]`, `[1,1]`, ...).
static LogicalResult verifyScalarVregAccess(Operation *op, BufType buffer,
                                            Type valueType) {
  if (valueType != buffer.getElementType())
    return op->emitOpError("expects a tensor matching the tile, or a scalar "
                           "whose type matches a one-element tile");
  int64_t elements = 1;
  for (int64_t dim : buffer.getShape()) {
    if (ShapedType::isDynamic(dim))
      return op->emitOpError("expects a static one-element tile for a scalar store");
    elements *= dim;
    if (elements != 1)
      return op->emitOpError("expects a one-element tile for a scalar store");
  }
  auto asTensor = RankedTensorType::get(buffer.getShape(),
                                        buffer.getElementType());
  return verifyVregAccess(op, buffer, asTensor);
}

LogicalResult VLoadOp::verify() {
  if (failed(verifyDist(*this, getDistAttr(), /*isLoad=*/true)))
    return failure();
  if (failed(verifyVregAccess(*this, getSrc().getType(), getResult().getType())))
    return failure();
  if (isPredicateTile(getSrc().getType())) {
    if (getIndex())
      return emitOpError(
          "predicate tile load takes no index; pld is not a gather");
    if (StringAttr dist = getDistAttr()) {
      StringRef value = dist.getValue();
      if (value != "NORM" && value != "US" && value != "DS")
        return emitOpError()
               << "predicate tile load only supports NORM, US, or DS dist hints";
    }
    return success();
  }
  // A gather has one element index per result lane; the index tensor has the
  // same shape as the result (matching the mask rule).
  if (Value index = getIndex()) {
    if (getDistAttr())
      return emitOpError("a dist hint cannot be combined with an indexed load");
    auto resultType = getResult().getType();
    int64_t elemBits = resultType.getElementTypeBitWidth();
    if (elemBits != 16 && elemBits != 32)
      return emitOpError("gather supports 16- and 32-bit element types only");
    auto indexType = dyn_cast<RankedTensorType>(index.getType());
    if (indexType) {
      if (elemBits == 16 && !indexType.getElementType().isInteger(16))
        return emitOpError("16-bit gather results require i16 indices");
      if (elemBits == 32 && !indexType.getElementType().isInteger(32))
        return emitOpError("32-bit gather results require i32 indices");
    }
    if (failed(verifyIndex(*this, index, resultType.getShape(), "gather",
                           /*allowI16=*/true)))
      return failure();
  }
  return success();
}

LogicalResult VStoreOp::verify() {
  if (failed(verifyDist(*this, getDistAttr(), /*isLoad=*/false)))
    return failure();
  BufType dst = getDst().getType();
  auto tensor = dyn_cast<RankedTensorType>(getValue().getType());
  bool predicate = isPredicateTile(dst);
  if (!tensor) {
    // The scalar form: a whole-tile reduction read back into one lane.
    if (predicate)
      return emitOpError(
          "predicate tile store requires a predicate tensor value");
    if (failed(verifyScalarVregAccess(*this, dst, getValue().getType())))
      return failure();
  } else if (failed(verifyVregAccess(*this, dst, tensor))) {
    return failure();
  }
  if (predicate) {
    if (getIndex())
      return emitOpError("predicate tile store takes no index");
    if (getMask())
      return emitOpError(
          "predicate tile store is unmasked and takes no mask");
    if (StringAttr dist = getDistAttr()) {
      if (dist.getValue() != "NORM_B8")
        return emitOpError()
               << "predicate tile store only supports NORM_B8 or no dist hint";
    }
    return success();
  }
  // A scatter writes value lane i at element index[i] of the tile.
  if (Value index = getIndex()) {
    if (getDistAttr())
      return emitOpError("a dist hint cannot be combined with an indexed store");
    if (!tensor)
      return emitOpError("a scalar store has a single lane and takes no index");
    if (tensor.getElementTypeBitWidth() != 32)
      return emitOpError("scatter supports 32-bit element types only");
    if (failed(verifyIndex(*this, index, tensor.getShape(), "scatter",
                           /*allowI16=*/false)))
      return failure();
  }
  // A masked store writes lanes of the same tile, so the mask carries exactly one
  // predicate lane per value lane.
  if (Value mask = getMask()) {
    if (!tensor)
      return emitOpError("a scalar store has a single lane and takes no mask");
    auto maskType = dyn_cast<RankedTensorType>(mask.getType());
    if (!maskType || !maskType.getElementType().isInteger(1) ||
        maskType.getShape() != tensor.getShape())
      return emitOpError("expects a mask with one i1 lane per value lane");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// AllocOp
//===----------------------------------------------------------------------===//

LogicalResult AllocOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// SubViewOp
//===----------------------------------------------------------------------===//

LogicalResult SubViewOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// GmOffsetOp
//===----------------------------------------------------------------------===//

LogicalResult GmOffsetOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// CopyOp
//===----------------------------------------------------------------------===//

LogicalResult CopyOp::verify() {
  if (failed(rejectPredicateBufferAccess(*this, getSrc(), "source")) ||
      failed(rejectPredicateBufferAccess(*this, getDst(), "destination")))
    return failure();
  if (getPredication().size() > 2)
    return emitOpError("expected at most a mask and a fill value");
  if (!getMask())
    return success();
  auto src = dyn_cast<BufType>(getSrc().getType());
  auto dst = dyn_cast<BufType>(getDst().getType());
  if (bool(src) == bool(dst))
    return emitOpError("masked copy requires exactly one buffer");
  auto buffer = src ? src : dst;
  auto mask = cast<RankedTensorType>(getMask().getType());
  if (!mask.getElementType().isInteger(1) || mask.getShape() != buffer.getShape())
    return emitOpError("mask must be an i1 tensor with the buffer shape");
  auto pointers = dyn_cast<RankedTensorType>((src ? getDst() : getSrc()).getType());
  auto ptr = pointers ? dyn_cast<mlir::triton::PointerType>(pointers.getElementType())
                      : mlir::triton::PointerType();
  if (!ptr || pointers.getShape() != buffer.getShape() ||
      ptr.getPointeeType() != buffer.getElementType())
    return emitOpError("pointer tensor must match the buffer shape and element type");
  if (auto other = getOther()) {
    if (!dst)
      return emitOpError("other requires a buffer destination");
    auto fill = cast<RankedTensorType>(other.getType());
    if (fill.getShape() != buffer.getShape() || fill.getElementType() != buffer.getElementType())
      return emitOpError("other must match the buffer shape and element type");
  }
  return success();
}

//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

LogicalResult LoadOp::verify() {
  if (failed(rejectPredicateBufferAccess(*this, getSrc(), "load source")) ||
      failed(rejectPredicateBufferAccess(*this, getResult(), "load result")))
    return failure();
  return success();
}

// tile.load %src attr-dict : type($src) -> type($result)
// tile.load %src [%i0, %i1] attr-dict : type($src) -> type($result)
void LoadOp::print(OpAsmPrinter &p) {
  p << ' ' << getSrc();
  auto indices = getIndices();
  if (!indices.empty()) {
    p << " [";
    llvm::interleaveComma(indices, p,
                          [&](Value v) { p.printOperand(v); });
    p << "]";
  }
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getSrc().getType();
  for (Value index : indices)
    p << ", " << index.getType();
  p << " -> " << getResult().getType();
}

ParseResult LoadOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand src;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> indices;
  Type srcType, resultType;

  if (parser.parseOperand(src))
    return failure();

  // Optional [indices]
  if (succeeded(parser.parseOptionalLSquare())) {
    if (parser.parseOperandList(indices) || parser.parseRSquare())
      return failure();
  }

  if (parser.parseOptionalAttrDict(result.attributes) || parser.parseColon() ||
      parser.parseType(srcType))
    return failure();

  SmallVector<Type, 4> indexTypes;
  for (unsigned i = 0, e = indices.size(); i < e; ++i)
    if (parser.parseComma() || parser.parseType(indexTypes.emplace_back()))
      return failure();

  if (parser.parseArrow() || parser.parseType(resultType))
    return failure();

  if (parser.resolveOperand(src, srcType, result.operands) ||
      parser.resolveOperands(indices, indexTypes, parser.getCurrentLocation(),
                             result.operands))
    return failure();

  result.addTypes(resultType);
  return success();
}

//===----------------------------------------------------------------------===//
// StoreOp
//===----------------------------------------------------------------------===//

LogicalResult StoreOp::verify() {
  if (failed(rejectPredicateBufferAccess(*this, getSrc(), "store source")) ||
      failed(rejectPredicateBufferAccess(*this, getDst(), "store destination")))
    return failure();
  return success();
}

// tile.store %src -> %dst attr-dict : type($src), type($dst)
// tile.store %src -> %dst [%i0, %i1] attr-dict : type($src), type($dst)
void StoreOp::print(OpAsmPrinter &p) {
  p << ' ' << getSrc() << " -> " << getDst();
  auto indices = getIndices();
  if (!indices.empty()) {
    p << " [";
    llvm::interleaveComma(indices, p,
                          [&](Value v) { p.printOperand(v); });
    p << "]";
  }
  p.printOptionalAttrDict((*this)->getAttrs());
  p << " : " << getSrc().getType() << ", " << getDst().getType();
  for (Value index : indices)
    p << ", " << index.getType();
}

ParseResult StoreOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand src, dst;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> indices;
  Type srcType, dstType;

  if (parser.parseOperand(src) || parser.parseArrow() ||
      parser.parseOperand(dst))
    return failure();

  // Optional [indices]
  if (succeeded(parser.parseOptionalLSquare())) {
    if (parser.parseOperandList(indices) || parser.parseRSquare())
      return failure();
  }

  if (parser.parseOptionalAttrDict(result.attributes) || parser.parseColon() ||
      parser.parseType(srcType) || parser.parseComma() ||
      parser.parseType(dstType))
    return failure();

  SmallVector<Type, 4> indexTypes;
  for (unsigned i = 0, e = indices.size(); i < e; ++i)
    if (parser.parseComma() || parser.parseType(indexTypes.emplace_back()))
      return failure();

  if (parser.resolveOperand(src, srcType, result.operands) ||
      parser.resolveOperand(dst, dstType, result.operands) ||
      parser.resolveOperands(indices, indexTypes, parser.getCurrentLocation(),
                             result.operands))
    return failure();

  return success();
}

//===----------------------------------------------------------------------===//
// VecFillOp
//===----------------------------------------------------------------------===//

LogicalResult VecFillOp::verify() {
  return rejectPredicateBufferAccess(*this, getBuf(), "vec_fill destination");
}

//===----------------------------------------------------------------------===//
// CubeLaunchOp
//===----------------------------------------------------------------------===//

LogicalResult CubeLaunchOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// CubeWaitOp
//===----------------------------------------------------------------------===//

LogicalResult CubeWaitOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// ReduceOp
//===----------------------------------------------------------------------===//

LogicalResult ReduceOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// ElemwiseOp
//===----------------------------------------------------------------------===//

LogicalResult ElemwiseOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// BroadcastOp
//===----------------------------------------------------------------------===//

LogicalResult BroadcastOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// CastOp
//===----------------------------------------------------------------------===//

LogicalResult CastOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// ToTensorOp
//===----------------------------------------------------------------------===//

LogicalResult ToTensorOp::verify() {
  if (failed(rejectPredicateBufferAccess(*this, getSrc(), "to_tensor source")))
    return failure();
  auto result = cast<ShapedType>(getResult().getType());
  if (isa<RankedTensorType>(result))
    return success();
  auto source = cast<BufType>(getSrc().getType());
  if (!result.hasRank() ||
      result.getShape() != source.getShape() ||
      result.getElementType() != source.getElementType())
    return emitOpError("storage view must preserve source shape and element type");
  return success();
}

//===----------------------------------------------------------------------===//
// StoreTensorOp
//===----------------------------------------------------------------------===//

LogicalResult StoreTensorOp::verify() {
  return rejectPredicateBufferAccess(*this, getDst(), "store_tensor destination");
}

//===----------------------------------------------------------------------===//
// SetFlagOp
//===----------------------------------------------------------------------===//

LogicalResult SetFlagOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// WaitFlagOp
//===----------------------------------------------------------------------===//

LogicalResult WaitFlagOp::verify() {
  return success();
}

//===----------------------------------------------------------------------===//
// PipeBarrierOp
//===----------------------------------------------------------------------===//

LogicalResult PipeBarrierOp::verify() {
  return success();
}
