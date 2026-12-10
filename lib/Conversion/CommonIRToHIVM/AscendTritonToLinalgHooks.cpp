/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */

#include "triton-shared/Conversion/CommonIRToHIVM/AscendTritonToLinalgHooks.h"

#include "triton-shared/Conversion/TritonToLinalgGeneric/GenericDebug.h"
#include "triton-shared/Conversion/TritonToLinalgGeneric/UseAnalysis.h"

#include "ascend/include/Dialect/TritonAscend/IR/TritonAscendDialect.h"
#include "ascend/include/Utils/DebugUtils.h"
#include "ascend/include/Utils/Utils.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"

#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Transforms/DialectConversion.h"

#include "triton/Dialect/Triton/IR/Dialect.h"

#include <optional>

using namespace mlir;
using namespace triton;

namespace TTOpConverters {
namespace {

UseAnalysisHooks buildAscendUseAnalysisHooks() {
  UseAnalysisHooks hooks;

  hooks.classifyBackendUse =
      [](Operation *op) -> std::optional<llvm::SmallVector<OperandUse>> {
    if (auto store = dyn_cast<triton::ascend::IndirectStoreOp>(op)) {
      llvm::SmallVector<OperandUse> uses{
          {0, UseType::MetaUse}, {1, UseType::DataUse}, {2, UseType::DataUse}};
      if (store.getMask())
        uses.push_back({3, UseType::DataUse});
      return uses;
    }
    if (isa<hivm::FixpipeOp, hivm::CopyOp>(op))
      return llvm::SmallVector<OperandUse>{{0, UseType::DataUse}};
    if (isa<hivm::CustomOp, hivm::CustomMacroOp>(op)) {
      llvm::SmallVector<OperandUse> uses;
      for (unsigned i = 0; i < op->getNumOperands(); ++i)
        uses.push_back({i, UseType::MixUse});
      return uses;
    }
    return std::nullopt;
  };

  hooks.forceMetaLoad = [](Operation *op) {
    return op->hasAttr(ConverterUtils::discreteAttrName);
  };

  hooks.classifyMetaUser = [](Operation *user,
                              Value result) -> std::optional<bool> {
    if (auto indirectStore = dyn_cast<triton::ascend::IndirectStoreOp>(user)) {
      return result == indirectStore.getSrc();
    }
    if (isa<hivm::CustomOp, hivm::CustomMacroOp>(user))
      return false;
    return std::nullopt;
  };

  hooks.isIndirectBoundary = [](Operation *op) {
    return isa<triton::ascend::IndirectStoreOp>(op);
  };

  hooks.isMultiResultMetaOp = [](Operation *op) {
    return isa<scope::ScopeOp>(op);
  };

  hooks.postProcessOp = [](Operation *op, const mlir::DataFlowSolver &) {
    if (op->hasAttr(ConverterUtils::discreteAttrName))
      setMixUseRecursively(op);
    if (auto atomicRmwOp = dyn_cast<triton::AtomicRMWOp>(op)) {
      auto mask = atomicRmwOp.getMask();
      if (mask && op->hasAttr(ConverterUtils::discreteMaskAttrName))
        setMixUseRecursively(mask.getDefiningOp());
    }
  };

  hooks.postProcessFunc = [](triton::FuncOp funcOp) {
    funcOp.walk([](hivm::CustomOp op) {
      if (isMetaUse(op))
        op->removeAttr("MetaUse");
    });
    funcOp.walk([](hivm::CustomMacroOp op) {
      if (isMetaUse(op))
        op->removeAttr("MetaUse");
    });
  };

  return hooks;
}

const UseAnalysisHooks &ascendUseAnalysisHooks() {
  static const UseAnalysisHooks hooks = buildAscendUseAnalysisHooks();
  return hooks;
}

} // namespace

void installAscendTritonToLinalgHooks() {
  setDebugNopHooks(
      [](Location loc, ConversionPatternRewriter &rewriter) {
        mlir::triton::debug::insertDebugNop(loc, rewriter);
      },
      [](Location loc, ConversionPatternRewriter &rewriter) {
        mlir::triton::debug::insertDebugNopForAllLines(loc, rewriter);
      });
  setUseAnalysisHooks(&ascendUseAnalysisHooks());
}

} // namespace TTOpConverters
