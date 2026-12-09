//===----------------------------------------------------------------------===//
// VectorizationPass — Task 2.3.1: Vectorize tiled linalg operations
//
// Targets:
//   1) linalg.matmul  -> vector.contract
//   2) linalg.generic -> vectorized arithmetic (SIMD-friendly)
//===----------------------------------------------------------------------===//

#define DEBUG_TYPE "quantforge-vectorization"

#include "QuantForge/Transforms/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/Dialect/Vector/Transforms/LoweringPatterns.h"
#include "mlir/Dialect/Vector/Transforms/VectorTransforms.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/Support/Debug.h"

using namespace mlir;
using namespace mlir::quantforge;

namespace {
/// Integer counterpart of vector::populateFoldArithExtensionPatterns (which in LLVM 18 only folds arith.extf): an i8 x i8 -> i32
/// matmul is vectorised as `contract(extsi(a), extsi(b), acc_i32)`; fold both extensions into the contraction so that the i8
/// operands stay visible to the Tensor Core lowering (m16n8k32 s8 x s8 -> s32).
struct FoldExtSIIntoContract : public OpRewritePattern<vector::ContractionOp> {
    using OpRewritePattern::OpRewritePattern;
    LogicalResult matchAndRewrite(vector::ContractionOp op, PatternRewriter &rewriter) const override {
        auto lhs = op.getLhs().getDefiningOp<arith::ExtSIOp>();
        auto rhs = op.getRhs().getDefiningOp<arith::ExtSIOp>();
        if (!lhs || !rhs)
            return failure();
        auto lt = dyn_cast<VectorType>(lhs.getIn().getType()), rt = dyn_cast<VectorType>(rhs.getIn().getType());
        if (!lt || !rt || lt.getElementType() != rt.getElementType())
            return failure();
        if (op.getKind() != vector::CombiningKind::ADD)
            return failure();
        rewriter.replaceOpWithNewOp<vector::ContractionOp>(op, lhs.getIn(), rhs.getIn(), op.getAcc(),
                                                           op.getIndexingMapsAttr(), op.getIteratorTypesAttr());
        return success();
    }
};

struct VectorizationPass
    : public PassWrapper<VectorizationPass, OperationPass<func::FuncOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(VectorizationPass)

    VectorizationPass() = default;
    VectorizationPass(const VectorizationPass &other)
        : PassWrapper<VectorizationPass, OperationPass<func::FuncOp>>(other) {
        foldExtension.setValue(other.foldExtension.getValue());
    }

    Option<bool> foldExtension{
        *this, "fold-extension",
        llvm::cl::desc("Fold arith.extf on contract operands into the "
                       "vector.contract (mixed-precision f16 x f16 -> f32). "
                       "Needed for Tensor Core lowering; the scalar "
                       "dot-product lowering requires uniform element types."),
        llvm::cl::init(false)};

    StringRef getArgument() const override {
        return "quantforge-vectorization";
    }

    StringRef getDescription() const override {
        return "Vectorize innermost linalg ops (matmul, generic) into "
               "vector.contract and SIMD arithmetic for GPU mapping.";
    }

    void getDependentDialects(DialectRegistry &registry) const override {
        registry.insert<vector::VectorDialect, linalg::LinalgDialect,
                        tensor::TensorDialect, arith::ArithDialect>();
    }

    void runOnOperation() override {
        func::FuncOp funcOp = getOperation();
        MLIRContext *ctx = &getContext();

        IRRewriter rewriter(ctx);
        // Vectorize from innermost ops first to maximize success rate.
        funcOp.walk<WalkOrder::PostOrder>([&](linalg::LinalgOp linalgOp) {
            // The split-K reduce of the partial results is not a tile of the GEMM: it
            // stays a linalg.generic and becomes its own (small) GPU kernel.
            if (linalgOp->hasAttr("quantforge.no_vectorize"))
                return;
            // Dynamic shapes often need prior tiling/padding; skip to avoid noisy
            // failures.
            if (linalgOp.hasDynamicShape()) {
                LLVM_DEBUG({
                    llvm::dbgs()
                        << "[QuantForge-Vectorization] Skipping dynamic-shaped op: ";
                    linalgOp->print(llvm::dbgs());
                    llvm::dbgs() << "\n";
                });
                return;
            }

            rewriter.setInsertionPoint(linalgOp);
            if (failed(linalg::vectorize(rewriter, linalgOp.getOperation()))) {
                linalgOp->emitWarning(
                    "Vectorization failed on static-shaped LinalgOp. Kernel will "
                    "fallback to scalar loops, leading to severe GPU performance "
                    "degradation.");
                LLVM_DEBUG({
                    llvm::dbgs() << "[QuantForge-Vectorization] Failed to vectorize op: ";
                    linalgOp->print(llvm::dbgs());
                    llvm::dbgs() << "\n";
                });
            } else {
                LLVM_DEBUG(
                    llvm::dbgs()
                    << "[QuantForge-Vectorization] Successfully vectorized op.\n");
            }
        });

        RewritePatternSet patterns(ctx);

        // Clean up transfer/reduction forms that often appear post-vectorization.
        vector::populateVectorTransferPermutationMapLoweringPatterns(patterns);
        vector::populateVectorReductionToContractPatterns(patterns);
        // Mixed precision (f16 operands, f32 accumulator): vectorization emits
        // arith.extf on the operands before the contract. Fold the extension into
        // vector.contract so the f16 operands stay visible to the Tensor Core
        // lowering (m16n8k16 f16 x f16 -> f32).
        if (foldExtension) {
            vector::populateFoldArithExtensionPatterns(patterns);
            patterns.add<FoldExtSIIntoContract>(ctx);
        }

        if (failed(applyPatternsAndFoldGreedily(funcOp, std::move(patterns)))) {
            signalPassFailure();
            return;
        }
    }
};
} // namespace

std::unique_ptr<Pass> mlir::quantforge::createVectorizationPass() {
    return std::make_unique<VectorizationPass>();
}

void mlir::quantforge::registerVectorizationPass() {
    PassRegistration<VectorizationPass>();
}
