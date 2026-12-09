//===- EmitWgmmaPass.cpp - Hopper (sm_90a) W4A16 GEMM backend -------------===//
//
// Replaces a W4A16 GEMM function (qf.unpack, qf.dequant, linalg.matmul on
// tensors) by a memref function with one gpu.launch that uses the warpgroup
// Tensor Core instruction:  C[M,N] += A[M,K] @ dequant(unpack(Wp[K,N/2])).
//
// One block = one warpgroup (128 threads) = one 64x64 output tile; K advances
// in steps of 16: stage A and the dequantised weights into smem, barrier,
// wgmma, wait, barrier. No TMA, no pipelining: correctness first.
//
// mode=emulate computes the same instruction with ordinary loads and FMAs,
// reading smem THROUGH the descriptors and filling the registers in the same
// layout, so that everything around wgmma runs and can be tested on any GPU.
//
//===----------------------------------------------------------------------===//

#include "QuantForge/Dialect/QuantForge/QuantForgeDialect.h"
#include "QuantForge/Dialect/QuantForge/QuantForgeOps.h"
#include "QuantForge/Transforms/Passes.h"
#include "QuantForge/Transforms/WgmmaLayout.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/GPU/IR/GPUDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/Pass/Pass.h"

using namespace mlir;
namespace wg = ::quantforge::wgmma;

namespace {

/// An index value with the operators WgmmaLayout.h needs.
struct E {
    ImplicitLocOpBuilder *b;
    Value v;
    E lit(int64_t c) const { return {b, b->create<arith::ConstantIndexOp>(c)}; }
    E operator+(E o) const { return {b, b->create<arith::AddIOp>(v, o.v)}; }
    E operator*(E o) const { return {b, b->create<arith::MulIOp>(v, o.v)}; }
    E operator/(E o) const { return {b, b->create<arith::DivUIOp>(v, o.v)}; }
    E operator%(E o) const { return {b, b->create<arith::RemUIOp>(v, o.v)}; }
    E operator+(int64_t c) const { return *this + lit(c); }
    E operator*(int64_t c) const { return *this * lit(c); }
    E operator/(int64_t c) const { return *this / lit(c); }
    E operator%(int64_t c) const { return *this % lit(c); }
};

struct EmitWgmmaPass
    : public PassWrapper<EmitWgmmaPass, OperationPass<ModuleOp>> {
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(EmitWgmmaPass)
    StringRef getArgument() const final { return "quantforge-emit-wgmma"; }
    StringRef getDescription() const final {
        return "Lower a W4A16 GEMM to a Hopper wgmma gpu.launch kernel";
    }
    Option<std::string> mode{*this, "mode",
                             llvm::cl::desc("native (sm_90a) | emulate"),
                             llvm::cl::init("native")};
    EmitWgmmaPass() = default;
    EmitWgmmaPass(const EmitWgmmaPass &o) : PassWrapper(o) {}

    void getDependentDialects(DialectRegistry &r) const override {
        r.insert<arith::ArithDialect, gpu::GPUDialect, LLVM::LLVMDialect,
                 memref::MemRefDialect, scf::SCFDialect>();
    }

    static Value asmOp(ImplicitLocOpBuilder &b, TypeRange results,
                       ValueRange args, StringRef text, StringRef constraints) {
        auto op = b.create<LLVM::InlineAsmOp>(
            results, args, text, constraints, /*has_side_effects=*/true,
            /*is_align_stack=*/false,
            LLVM::AsmDialectAttr::get(b.getContext(), LLVM::AsmDialect::AD_ATT),
            /*operand_attrs=*/ArrayAttr());
        return results.empty() ? Value() : op->getResult(0);
    }

    /// The PTX instruction: acc += A(descA) @ B(descB)^T.
    static SmallVector<Value> native(ImplicitLocOpBuilder &b, ValueRange acc,
                                     Value descA, Value descB) {
        SmallVector<Type> f32s(wg::kRegs, b.getF32Type());
        auto st = LLVM::LLVMStructType::getLiteral(b.getContext(), f32s);
        std::string text = "{.reg .pred p; mov.pred p, -1; "
                           "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {";
        std::string cons;
        for (int i = 0; i < wg::kRegs; ++i) {
            text += (i ? ", $" : "$") + std::to_string(i);
            cons += "=f,";
        }
        for (int i = 0; i < wg::kRegs; ++i)
            cons += std::to_string(i) + ",";
        cons += "l,l";
        // scale-d, imm-scale-a, imm-scale-b, imm-trans-a, imm-trans-b (0 = K-major)
        text += "}, $64, $65, p, 1, 1, 0, 0;}";
        SmallVector<Value> args(acc.begin(), acc.end());
        args.append({descA, descB});
        asmOp(b, {}, {}, "wgmma.fence.sync.aligned;", "");
        Value res = asmOp(b, st, args, text, cons);
        asmOp(b, {}, {}, "wgmma.commit_group.sync.aligned;", "");
        asmOp(b, {}, {}, "wgmma.wait_group.sync.aligned 0;", "");
        SmallVector<Value> out;
        for (int i = 0; i < wg::kRegs; ++i)
            out.push_back(b.create<LLVM::ExtractValueOp>(res, i));
        return out;
    }

    /// The same, one thread at a time with ld.shared + FMA.
    static SmallVector<Value> emulated(ImplicitLocOpBuilder &b, ValueRange acc,
                                       Value descA, Value descB, E tid) {
        Type i64 = b.getI64Type(), i32 = b.getI32Type(), i16 = b.getIntegerType(16);
        auto field = [&](Value d, int shift) -> E {
            Value v = b.create<arith::ShRUIOp>(
                d, b.create<arith::ConstantIntOp>(shift, i64));
            v = b.create<arith::AndIOp>(
                v, b.create<arith::ConstantIntOp>(0x3fff, i64));
            v = b.create<arith::MulIOp>(v, b.create<arith::ConstantIntOp>(16, i64));
            return {&b, b.create<arith::IndexCastUIOp>(b.getIndexType(), v)};
        };
        auto loader = [&](Value d) {
            E base = field(d, 0), lead = field(d, 16), stride = field(d, 32);
            return [&b, base, lead, stride, i16, i32](E row, int k) -> Value {
                E addr = base + (row % 8) * 16 + (row / 8) * stride +
                         lead * (k / 8) + (k % 8) * 2;
                Value a32 = b.create<arith::IndexCastUIOp>(i32, addr.v);
                Value h = asmOp(b, i16, a32, "ld.shared.u16 $0, [$1];", "=h,r");
                Value f = b.create<arith::BitcastOp>(b.getF16Type(), h);
                return b.create<arith::ExtFOp>(b.getF32Type(), f);
            };
        };
        auto a = loader(descA), w = loader(descB);
        SmallVector<Value> out(acc.begin(), acc.end());
        for (int i = 0; i < wg::kRegs; ++i) {
            E m = wg::accRow(tid, i), n = wg::accCol(tid, i);
            for (int k = 0; k < wg::kK; ++k) {
                Value p = b.create<arith::MulFOp>(a(m, k), w(n, k));
                out[i] = b.create<arith::AddFOp>(out[i], p);
            }
        }
        return out;
    }

    void runOnOperation() override {
        if (mode != "native" && mode != "emulate") {
            getOperation().emitError(
                "quantforge-emit-wgmma: mode must be native | emulate");
            return signalPassFailure();
        }
        for (auto func :
             llvm::make_early_inc_range(getOperation().getOps<func::FuncOp>()))
            if (!func.isExternal())
                lower(func);
    }

    void lower(func::FuncOp func) {
        auto fail = [&](const Twine &why) {
            func.emitError("quantforge-emit-wgmma: ") << why;
            signalPassFailure();
        };
        // Match exactly  matmul(arg0, dequant(unpack(arg1), arg2, arg3), arg4).
        auto ret = dyn_cast<func::ReturnOp>(func.getBody().front().getTerminator());
        if (func.getNumArguments() != 5 || !ret || ret.getNumOperands() != 1)
            return fail("expected the 5-argument W4A16 GEMM function");
        auto mm = ret.getOperand(0).getDefiningOp<linalg::MatmulOp>();
        if (!mm || mm.getInputs()[0] != func.getArgument(0) ||
            mm.getOutputs()[0] != func.getArgument(4))
            return fail("expected linalg.matmul(act, weights) into the last argument");
        auto dq = mm.getInputs()[1].getDefiningOp<mlir::quantforge::DequantOp>();
        auto up = dq ? dq->getOperand(0).getDefiningOp<mlir::quantforge::UnpackOp>()
                     : mlir::quantforge::UnpackOp();
        if (!up || up->getOperand(0) != func.getArgument(1) ||
            dq->getOperand(1) != func.getArgument(2) ||
            dq->getOperand(2) != func.getArgument(3) || dq->hasAttr("fp8"))
            return fail("only 4-bit weights: dequant(unpack(arg1), arg2, arg3)");

        SmallVector<Type> types;
        for (Type t : func.getArgumentTypes()) {
            auto rt = dyn_cast<RankedTensorType>(t);
            if (!rt || !rt.hasStaticShape())
                return fail("static tensor shapes only");
            types.push_back(MemRefType::get(rt.getShape(), rt.getElementType()));
        }
        auto cTy = cast<MemRefType>(types[4]);
        auto aTy = cast<MemRefType>(types[0]);
        auto sTy = cast<MemRefType>(types[2]);
        if (!cTy.getElementType().isF32() || !aTy.getElementType().isF16() ||
            !sTy.getElementType().isF16())
            return fail("needs f16 activations and scales, f32 accumulator");
        const int64_t M = cTy.getDimSize(0), N = cTy.getDimSize(1),
                      K = aTy.getDimSize(1);
        if (M % wg::kM || N % wg::kN || K % wg::kK)
            return fail("M and N must be multiples of 64, K of 16");
        if (sTy.getRank() != 0 && sTy.getRank() != 2)
            return fail("scale / zero point must be scalars or [K/G, N]");
        const int64_t group = sTy.getRank() ? K / sTy.getDimSize(0) : K;

        // New function: same operands as memrefs.
        OpBuilder top(func);
        auto nf = top.create<func::FuncOp>(
            func.getLoc(), func.getName(),
            top.getFunctionType(types, {types[4]}));
        Block *entry = nf.addEntryBlock();
        ImplicitLocOpBuilder b(func.getLoc(), nf.getContext());
        b.setInsertionPointToStart(entry);
        auto cst = [&](int64_t v) -> Value {
            return b.create<arith::ConstantIndexOp>(v);
        };
        Value one = cst(1);
        Value gx = cst(N / wg::kN), gy = cst(M / wg::kM), bx = cst(wg::kThreads);
        auto launch = b.create<gpu::LaunchOp>(gx, gy, one, bx, one, one);
        b.create<func::ReturnOp>(ValueRange{entry->getArgument(4)});
        b.setInsertionPointToStart(&launch.getBody().front());

        Value act = entry->getArgument(0), wp = entry->getArgument(1),
              scale = entry->getArgument(2), zp = entry->getArgument(3),
              c = entry->getArgument(4);
        Type f16 = b.getF16Type(), f32 = b.getF32Type(), i32 = b.getI32Type(),
             i64 = b.getI64Type();
        auto space = gpu::AddressSpaceAttr::get(b.getContext(),
                                                gpu::AddressSpace::Workgroup);
        auto smemTy = MemRefType::get({wg::kTileElems}, f16,
                                      MemRefLayoutAttrInterface(), space);
        // The start-address field counts in 16-byte units; 128 matches CUTLASS.
        Value sa = b.create<memref::AllocOp>(smemTy, b.getI64IntegerAttr(128));
        Value sb = b.create<memref::AllocOp>(smemTy, b.getI64IntegerAttr(128));
        auto descriptor = [&](Value smem) -> Value {
            Value p = b.create<memref::ExtractAlignedPointerAsIndexOp>(smem);
            Value v = b.create<arith::IndexCastUIOp>(i64, p);
            v = b.create<arith::ShRUIOp>(v, b.create<arith::ConstantIntOp>(4, i64));
            v = b.create<arith::AndIOp>(v,
                                        b.create<arith::ConstantIntOp>(0x3fff, i64));
            return b.create<arith::OrIOp>(
                v, b.create<arith::ConstantIntOp>(wg::descriptorHigh(), i64));
        };
        Value descA = descriptor(sa), descB = descriptor(sb);

        E tid{&b, launch.getThreadIds().x};
        E m0 = E{&b, launch.getBlockIds().y} * wg::kM;
        E n0 = E{&b, launch.getBlockIds().x} * wg::kN;
        Value zero = b.create<arith::ConstantOp>(b.getF32FloatAttr(0.0f));
        SmallVector<Value> init(wg::kRegs, zero);

        auto loop = b.create<scf::ForOp>(
            cst(0), cst(K), cst(wg::kK), init,
            [&](OpBuilder &nb, Location loc, Value k0v, ValueRange acc) {
                OpBuilder::InsertionGuard guard(b);
                b.setInsertionPoint(nb.getInsertionBlock(),
                                    nb.getInsertionPoint());
                E k0{&b, k0v};
                // Each thread stages 8 consecutive k of one row of A and of W^T.
                constexpr int kPerThread = wg::kTileElems / wg::kThreads;
                for (int j = 0; j < kPerThread; ++j) {
                    E elem = tid * kPerThread + j;
                    E row = elem / wg::kK, kk = elem % wg::kK;
                    E off = wg::smemElement(row, kk);
                    Value a = b.create<memref::LoadOp>(
                        act, ValueRange{(m0 + row).v, (k0 + kk).v});
                    b.create<memref::StoreOp>(a, sa, ValueRange{off.v});

                    E n = n0 + row, k = k0 + kk;
                    Value byte = b.create<memref::LoadOp>(
                        wp, ValueRange{k.v, (n / 2).v});
                    Value u = b.create<arith::ExtUIOp>(i32, byte);
                    Value sh = b.create<arith::IndexCastUIOp>(i32, ((n % 2) * 4).v);
                    u = b.create<arith::ShRUIOp>(u, sh);
                    u = b.create<arith::AndIOp>(
                        u, b.create<arith::ConstantIntOp>(15, i32));
                    SmallVector<Value> idx;
                    if (sTy.getRank())
                        idx = {(k / group).v, n.v};
                    Value s = b.create<memref::LoadOp>(scale, idx);
                    Value z = b.create<memref::LoadOp>(zp, idx);
                    Value diff = b.create<arith::SubIOp>(
                        u, b.create<arith::ExtSIOp>(i32, z));
                    Value w = b.create<arith::MulFOp>(
                        b.create<arith::SIToFPOp>(f32, diff),
                        b.create<arith::ExtFOp>(f32, s));
                    w = b.create<arith::TruncFOp>(f16, w);
                    b.create<memref::StoreOp>(w, sb, ValueRange{off.v});
                }
                b.create<gpu::BarrierOp>();
                SmallVector<Value> next =
                    mode == "native" ? native(b, acc, descA, descB)
                                     : emulated(b, acc, descA, descB, tid);
                // every warp is done with smem before the next tile is staged
                b.create<gpu::BarrierOp>();
                b.create<scf::YieldOp>(next);
            });
        for (int i = 0; i < wg::kRegs; ++i) {
            Value ix[] = {(m0 + wg::accRow(tid, i)).v, (n0 + wg::accCol(tid, i)).v};
            Value old = b.create<memref::LoadOp>(c, ix);
            b.create<memref::StoreOp>(
                b.create<arith::AddFOp>(old, loop.getResult(i)), c, ix);
        }
        b.create<gpu::TerminatorOp>();
        func.erase();
    }
};

} // namespace

void mlir::quantforge::registerEmitWgmmaPass() {
    PassRegistration<EmitWgmmaPass>();
}
