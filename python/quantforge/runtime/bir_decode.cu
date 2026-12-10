// EXPERIMENTAL decode kernel for 1..16 rows of a W4A16 GEMM with group size 128: the weights are kept in registers.
//
// The compiled kernels stage the dequantised B tile through shared memory and a barrier. This one loads 16 B per thread of weights that were repacked
// (`bir_repack_cuda`) into the order of the mma.m16n8k16 B fragments of a 64-column strip, and dequantises straight into the mma operands: no shared
// memory and no barrier for B. The activations (16 rows, zero-filled past `rows`) go through shared memory with cp.async and ldmatrix.
// K is split in S slices (one grid dimension); every slice writes its own f32 partial sums and the last block of each column strip adds the S of
// them (and the bias) as f16: one kernel, no memset, deterministic. Prototype and measurements: benchmarks/proto/bir_warm.cu, CHANGELOG.md.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <tuple>
#include <cstdint>
#include <map>
#include <mutex>
#include <vector>

namespace {

#include "bir/common.cuh"

#include "bir/small.cuh"

#include "bir/medium.cuh"

// K slices of bir_gemm_mk. Measured per layer shape and row bucket (16 / 32 / 48 / 64) by planners/bir_plan.py, which hands the answer over
// with `bir_mk_plan`; without a plan, the slice count whose grid is nearest, in ratio, to MK_TARGET blocks per SM. The best measured split is
// 2-3 blocks per SM on the RTX 3090 (82 SMs; 3584 x 3584 at 64 rows: S = 4 42.0 us, S = 14 64.5) but up to 13 on the RTX 4050 (4096 x 4096:
// S = 4 59.4 us at 32 rows, S = 1 68.6), hence the planner.
constexpr double MK_TARGET = 3.0;
int64_t mk_splits(int64_t K, int64_t N, int sms) {
    const int64_t chunks = K / G, strips = N / 64;
    const double want = MK_TARGET * sms;
    int64_t best = 1;
    double best_d = 1e30;
    for (int64_t s = 1; s <= chunks; ++s) {
        if (chunks % s || chunks / s < 2) continue;
        const double blocks = static_cast<double>(strips * s), d = std::max(blocks / want, want / blocks);
        if (d < best_d) { best = s; best_d = d; }
    }
    return best;
}

std::mutex mk_mu;
std::map<std::tuple<int, int64_t, int64_t>, std::array<int64_t, 4>> mk_plans;    // (device, K, N) -> S of 16 / 32 / 48 / 64 rows, 0: none

int64_t mk_choose(int device, int64_t K, int64_t N, int64_t M, bool b3 = false) {
    {
        std::lock_guard<std::mutex> lock(mk_mu);
        auto it = mk_plans.find({device + (b3 ? 1000 : 0), K, N});          // plans of 3-bit layers are filed under device + 1000
        if (it != mk_plans.end()) {
            const int64_t s = it->second[std::min<int64_t>(3, (M - 1) / 16)];
            if (s > 0 && (K / G) % s == 0) return s;
        }
    }
    int sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return mk_splits(K, N, sms);
}

#include "bir/prefill.cuh"

// Tile of bir_gemm_pf (1: 64 x 128, 2: 128 x 256, 3: 64 x 128 with 2 stages and 3 blocks per SM) per layer shape and row bucket, measured by planners/bir_plan.py (`bir_pf_plan`); without a plan
// the rule of bir_prefill decides. Buckets of the row count: <= 96, <= 128, <= 192, <= 384, <= 768, <= 1536, <= 3072, more.
constexpr int PF_BUCKETS = 8;
// a plan entry (and the cfg of variant 4): tile 0..3 + 8 * K split (0: no split)
bool pf_cfg_ok(int64_t c) { return c >= 0 && (c & 7) <= 6 && (c >> 3) <= 16; }
std::map<std::tuple<int, int64_t, int64_t>, std::array<int64_t, PF_BUCKETS>> pf_plans;       // (device, K, N) -> cfg per bucket, 0: none
int pf_bucket(int64_t M) { return M <= 96 ? 0 : M <= 128 ? 1 : M <= 192 ? 2 : M <= 384 ? 3 : M <= 768 ? 4 : M <= 1536 ? 5 : M <= 3072 ? 6 : 7; }

int64_t pf_choose(int device, int64_t K, int64_t N, int64_t M) {
    std::lock_guard<std::mutex> lock(mk_mu);
    auto it = pf_plans.find({device, K, N});
    return it == pf_plans.end() ? 0 : it->second[pf_bucket(M)];
}

template <int MT, int WN, int PS, int MB = 1, bool SPLIT = false, int WM = PF_WM, bool SB = false>
void launch_pf(const __half *xa, const uint4 *bp, const uint4 *sp, const uint2 *zp, const __half *bb, __half *yy, int m, int k, int n,
               int dev, cudaStream_t stream, int splits = 1, float *part = nullptr, unsigned *cnt = nullptr) {
    constexpr int BM = WM * MT * 16;
    const size_t sm = static_cast<size_t>(PS) * (BM * G * 2 + (SB ? 8 * WN * 512 : 0));
    static std::atomic<bool> raised[64];
    if (sm >= 32 * 1024 && (dev >= 64 || !raised[dev].load())) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(bir_gemm_pf<MT, WN, PS, MB, SPLIT, WM, SB>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)));
        if (dev < 64) raised[dev].store(true);
    }
    const dim3 grid(static_cast<unsigned>(n / (64 * WN)), static_cast<unsigned>((m + BM - 1) / BM), static_cast<unsigned>(splits));
    bir_gemm_pf<MT, WN, PS, MB, SPLIT, WM, SB><<<grid, WM * WN * 32, sm, stream>>>(xa, bp, sp, zp, bb, yy, m, k, n, part, cnt);
}

// the tile `cfg` (see bir_pf_plan); `big`: the rule without a plan
template <bool SPLIT>
void launch_pf_cfg(int64_t cfg, bool big, const __half *xa, const uint4 *bp, const uint4 *sp, const uint2 *zp, const __half *bb, __half *yy, int m, int k, int n,
                   int dev, cudaStream_t st, int splits, float *pp, unsigned *cnt) {
#define QF_PF(...) launch_pf<__VA_ARGS__>(xa, bp, sp, zp, bb, yy, m, k, n, dev, st, splits, pp, cnt)
    if (cfg == 3) QF_PF(2, 2, 2, 3, SPLIT);                                  // 64 x 128, 2 stages, 3 blocks per SM (<= 168 registers)
    else if (cfg == 4) QF_PF(4, 4, 3, 1, SPLIT, 1);                          // 64 x 256, 4 row tiles per warp
    else if (cfg == 5) QF_PF(2, 2, 3, 1, SPLIT, PF_WM, true);                // tile 1 with the weights staged in shared memory
    else if (cfg == 6) QF_PF(2, 2, 2, 3, SPLIT, PF_WM, true);                // tile 3 with the weights staged
    else if (big) QF_PF(4, 4, 3, 1, SPLIT);                                  // 128 x 256
    else QF_PF(2, 2, 3, 1, SPLIT);                                           // 64 x 128
#undef QF_PF
}

// bir_gemm_mk for mt 16-row tiles with WK warps per block and prefetch distance PF. Shared memory: the staged activations, at least the
// (WK - 1) * 4 KiB of the final reduction; past 48 KiB it is raised once per device.
template <int WK, int PF, int NH = 1, int BITS = 4>
void launch_mk(int mt, dim3 grid, int dev, cudaStream_t stream, const __half *xa, const uint4 *bp, const uint4 *sp, const uint2 *zp, float *pp,
               unsigned *cnt, const __half *bb, __half *yy, int m, int k, int n, int kl) {
    const size_t sm = std::max(static_cast<size_t>(STAGES) * mt * 16 * G * 2, static_cast<size_t>(WK - 1) * mt * 4096);
    static std::atomic<bool> raised[4][64];                              // per mt (one kernel each) and device
    auto go = [&](auto kernel) {
        if (sm >= 32 * 1024 && (dev >= 64 || !raised[mt - 1][dev].load())) {      // + the static shared memory of split_reduce
            C10_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)));
            if (dev < 64) raised[mt - 1][dev].store(true);
        }
        kernel<<<grid, WK * NH * 32, sm, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
    };
    if (mt == 1) go(bir_gemm_mk<1, WK, PF, NH, BITS>);
    else if (mt == 2) go(bir_gemm_mk<2, WK, PF, NH, BITS>);
    else if (mt == 3) go(bir_gemm_mk<3, WK, PF, NH, BITS>);
    else go(bir_gemm_mk<4, WK, PF, NH, BITS>);
}

#include "bir/repack.cuh"

// Arrival counters of the split-K epilogue, one per column strip: zero when allocated and put back to zero by every call. A call and the
// next one reuse the buffer only if they cannot overlap, so there is one buffer per (device, stream): calls on one stream run in order,
// calls on two streams may run at the same time. The buffer is fixed in size and never freed or moved, so a CUDA graph can keep the
// address it captured (a graph replayed on another stream still uses the buffer of the capture stream; replaying it while eager calls run
// on that stream is not supported).
// A stream first seen while it is being captured must not allocate here: the buffer would come from the graph's memory pool and its zeroing
// would only be recorded in that graph, so the other graphs of the pool (vLLM captures one per batch size) would replay with whatever the
// pool block held before (wrong outputs in vLLM whenever some layer had S > 1). Such a stream takes one of the SPARE buffers that
// `reserve_counters` (called when weights are repacked, outside any capture) allocated and zeroed beforehand.
constexpr int64_t COUNTERS = 65536, SPARE = 4;
std::mutex counters_mu;
std::map<std::pair<int, cudaStream_t>, at::Tensor> counter_bufs;
std::map<int, std::vector<at::Tensor>> counter_spares;

void reserve_counters(int device) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(device).stream(), &st));
    if (st != cudaStreamCaptureStatusNone) return;
    std::lock_guard<std::mutex> lock(counters_mu);
    auto &v = counter_spares[device];
    if (static_cast<int64_t>(v.size()) >= SPARE) return;
    while (static_cast<int64_t>(v.size()) < SPARE)
        v.push_back(at::zeros({COUNTERS}, at::TensorOptions().device(at::kCUDA, device).dtype(at::kInt)));
    at::cuda::getCurrentCUDAStream(device).synchronize();        // zero before any other stream (or a graph) uses them
}

unsigned *counters(int device, cudaStream_t stream, int64_t n) {
    TORCH_CHECK(n <= COUNTERS, "bir_decode: N too large for the split-K counters");
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    C10_CUDA_CHECK(cudaStreamIsCapturing(stream, &st));
    std::lock_guard<std::mutex> lock(counters_mu);
    at::Tensor &t = counter_bufs[{device, stream}];
    if (!t.defined()) {
        if (st != cudaStreamCaptureStatusNone) {
            auto &v = counter_spares[device];
            TORCH_CHECK(!v.empty(), "bir_decode: split-K counters for a new stream needed during CUDA graph capture and none reserved; "
                        "run one call on this stream before capturing (or repack weights first)");
            t = v.back();
            v.pop_back();
        } else {
            t = at::zeros({COUNTERS}, at::TensorOptions().device(at::kCUDA, device).dtype(at::kInt));
        }
    }
    return reinterpret_cast<unsigned *>(t.data_ptr<int>());
}

} // namespace

// Weights of the standard layout (packed [K, N/2] int8, low nibble = even column; scale [K/128, N] f16; zero [K/128, N] int8 0..15) in the layout of
// `bir_decode_cuda`: one flat uint8 tensor [Bp | Sp | Zp] (all of it 16-byte aligned).
at::Tensor bir_repack_cuda(const at::Tensor &packed, const at::Tensor &scale, const at::Tensor &zero, int64_t variant) {
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kChar && packed.is_contiguous() && packed.dim() == 2, "bir_repack: packed must be a contiguous int8 [K, N/2] CUDA tensor");
    const int64_t K = packed.size(0), N = packed.size(1) * 2;
    TORCH_CHECK(K % G == 0 && N % (64 * WARPS) == 0, "bir_repack: K % 128 and N % 128 must be 0");
    TORCH_CHECK(scale.scalar_type() == at::kHalf && scale.is_contiguous() && scale.size(0) == K / G && scale.size(1) == N, "bir_repack: scale must be f16 [K/128, N]");
    TORCH_CHECK(zero.scalar_type() == at::kChar && zero.is_contiguous() && zero.sizes() == scale.sizes(), "bir_repack: zero must be int8 [K/128, N]");
    c10::cuda::CUDAGuard guard(packed.device());
    reserve_counters(packed.device().index());
    const int64_t nb64 = N / 64, nB = (K / 16) * nb64 * 32, nS = (K / G) * nb64 * 8;
    TORCH_CHECK(variant >= 0 && variant <= 2, "bir_repack: variant 0 (standard), 1 (K permuted) or 2 (K permuted, 3-bit values 0..7)");
    const int64_t bB = variant == 2 ? nB * 12 : nB * 16;            // bytes of the weights; scales and zeros follow
    // the 3-bit layout is int8, the 4-bit ones uint8: the kernels read the bit width off the dtype
    at::Tensor out = at::empty({bB + nS * 16 + nS * 8}, packed.options().dtype(variant == 2 ? at::kChar : at::kByte));
    uint8_t *base = reinterpret_cast<uint8_t *>(out.data_ptr());
    const int threads = 256;
    const int64_t blocks = (std::max(nB, nS) + threads - 1) / threads;
    bir_repack<<<static_cast<unsigned>(blocks), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t *>(packed.data_ptr<int8_t>()), reinterpret_cast<const __half *>(scale.data_ptr<at::Half>()),
        reinterpret_cast<const uint8_t *>(zero.data_ptr<int8_t>()), reinterpret_cast<uint4 *>(base), reinterpret_cast<uint4 *>(base + bB),
        reinterpret_cast<uint2 *>(base + bB + nS * 16), static_cast<int>(K), static_cast<int>(N), static_cast<int>(variant));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Any number of rows through bir_gemm_pf (variant 4 of bir_decode, the S argument is `cfg`: 0 = by row count, 1 / 2 = a fixed tile).
at::Tensor bir_prefill(const at::Tensor &x, const at::Tensor &weights, int64_t K, int64_t N, int64_t cfg, const c10::optional<at::Tensor> &bias) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() == 2 && x.size(1) == K && x.size(0) >= 1,
                "bir_decode variant 4: x must be a contiguous f16 [M, K] CUDA tensor");
    TORCH_CHECK(K % G == 0 && N % 128 == 0 && pf_cfg_ok(cfg) && (((cfg & 7) != 2 && (cfg & 7) != 4) || N % 256 == 0),
                "bir_decode variant 4: K % 128 and N % 128 (tile 2: 256) must be 0, cfg = tile 0..6 + 8 * K split (0..16)");
    const int64_t nb64 = N / 64, nB = (K / 16) * nb64 * 32, nS = (K / G) * nb64 * 8;
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.numel() >= nB * 16 + nS * 24, "bir_decode: weights are not those of bir_repack for this K, N");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(weights.data_ptr()) & 15) == 0, "bir_decode: unaligned");
    const at::Tensor b = bias.has_value() ? bias->contiguous() : at::Tensor();
    TORCH_CHECK(!bias.has_value() || (b.scalar_type() == at::kHalf && b.numel() == N), "bir_decode: bias must be f16 [N]");
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t M = x.size(0);
    at::Tensor y = at::empty({M, N}, x.options());
    const uint8_t *base = reinterpret_cast<const uint8_t *>(weights.data_ptr());
    const uint4 *bp = reinterpret_cast<const uint4 *>(base), *sp = reinterpret_cast<const uint4 *>(base + nB * 16);
    const uint2 *zp = reinterpret_cast<const uint2 *>(base + nB * 16 + nS * 16);
    const __half *xa = reinterpret_cast<const __half *>(x.data_ptr<at::Half>());
    const __half *bb = bias.has_value() ? reinterpret_cast<const __half *>(b.data_ptr<at::Half>()) : nullptr;
    __half *yy = reinterpret_cast<__half *>(y.data_ptr<at::Half>());
    const int m = static_cast<int>(M), k = static_cast<int>(K), n = static_cast<int>(N), dev = x.device().index();
    cudaStream_t st = at::cuda::getCurrentCUDAStream().stream();
    // cfg 1: 64 x 128 tiles, 2: 128 x 256; 0: the second from 2048 rows (RTX 4050: it wins at 2048 rows on all four shapes measured, the
    // first below 1024 on all but one)
    if (cfg == 0) cfg = pf_choose(x.device().index(), K, N, M);
    int splits = static_cast<int>(cfg >> 3);
    cfg &= 7;
    if (splits < 2 || splits > K / G) splits = 1;
    if ((cfg == 2 || cfg == 4) && N % 256) cfg = 1;
    const bool big = cfg == 2 || (cfg == 0 && M >= 2048 && N % 256 == 0);
    if (splits > 1) {
        const at::Tensor part = at::empty({splits, M, N}, x.options().dtype(at::kFloat));
        unsigned *cnt = counters(dev, st, (N / 64) * ((M + 63) / 64));
        launch_pf_cfg<true>(cfg, big, xa, bp, sp, zp, bb, yy, m, k, n, dev, st, splits, part.data_ptr<float>(), cnt);
    } else
        launch_pf_cfg<false>(cfg, big, xa, bp, sp, zp, bb, yy, m, k, n, dev, st, 1, nullptr, nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// Any number of rows with 3-bit weights: dequantise the layer to f16 (bir_dequant3) and multiply with cuBLAS. Temporary K x N f16, freed at the end of the call.
at::Tensor bir_prefill3(const at::Tensor &x, const at::Tensor &weights, int64_t K, int64_t N, const c10::optional<at::Tensor> &bias) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() == 2 && x.size(1) == K, "bir_decode 3-bit prefill: x must be a contiguous f16 [M, K] CUDA tensor");
    const int64_t nb64 = N / 64, nB = (K / 16) * nb64 * 32, nS = (K / G) * nb64 * 8;
    TORCH_CHECK(weights.numel() >= nB * 12 + nS * 24, "bir_decode: weights are not those of bir_repack variant 2 for this K, N");
    c10::cuda::CUDAGuard guard(x.device());
    const uint8_t *base = reinterpret_cast<const uint8_t *>(weights.data_ptr());
    at::Tensor w = at::empty({K, N}, x.options());
    const int threads = 256;
    bir_dequant3<<<static_cast<unsigned>((nB + threads - 1) / threads), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint32_t *>(base), reinterpret_cast<const uint4 *>(base + nB * 12), reinterpret_cast<const uint2 *>(base + nB * 12 + nS * 16),
        reinterpret_cast<__half *>(w.data_ptr<at::Half>()), static_cast<int>(K), static_cast<int>(N));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    at::Tensor y = at::matmul(x, w);
    if (bias.has_value()) y = y + bias->to(at::kHalf);
    return y;
}

// x [M <= 16, K] f16 @ the repacked weights of `bir_repack_cuda` (any shape, may be padded at the end), K split in S slices (K / 128 % S == 0): f16 [M, N], + bias [N] f16 when given.
at::Tensor bir_decode_cuda(const at::Tensor &x, const at::Tensor &weights, int64_t K, int64_t N, int64_t S, const c10::optional<at::Tensor> &bias,
                           int64_t variant) {
    // variant 3: bir_gemm_mk with these S slices; variant 2 with more than 8 rows: bir_gemm_mk with its own split (mk_splits). RTX 4050, 16 rows,
    // 4 layer shapes: bir_gemm_mk 0.98-1.04x Marlin, bir_gemm_sw<true> (the 9..16-row path before) 0.96-1.02x; in vLLM the latter lost 6 % at 16 requests
    const bool mk = variant == 3 || variant >= 5 || (variant == 2 && x.dim() == 2 && x.size(0) > 8);
    const int bits = weights.scalar_type() == at::kChar ? 3 : 4;      // bir_repack variant 2 (3-bit values) is int8
    if (variant == 4) return bits == 3 ? bir_prefill3(x, weights, K, N, bias) : bir_prefill(x, weights, K, N, S, bias);
    TORCH_CHECK(bits == 4 || variant == 2 || variant == 3, "bir_decode: 3-bit weights run variants 2, 3 (decode) and 4 (prefill)");
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() == 2 && x.size(1) == K && x.size(0) >= 1 &&
                x.size(0) <= (mk ? MK_ROWS : ROWS), "bir_decode: x must be a contiguous f16 [1..16, K] CUDA tensor (variants 2, 3: [1..64, K])");
    if (mk && variant == 2) S = mk_choose(x.device().index(), K, N, x.size(0), bits == 3);
    TORCH_CHECK(K % G == 0 && N % (64 * WARPS) == 0 && S >= 1 && (K / G) % S == 0, "bir_decode: bad K / N / S");
    const int64_t nb64 = N / 64, nB = (K / 16) * nb64 * 32, nS = (K / G) * nb64 * 8;
    const int64_t bB = bits == 3 ? nB * 12 : nB * 16;
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.numel() >= bB + nS * 24, "bir_decode: weights are not those of bir_repack for this K, N");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(weights.data_ptr()) & 15) == 0, "bir_decode: unaligned");
    const at::Tensor b = bias.has_value() ? bias->contiguous() : at::Tensor();
    TORCH_CHECK(!bias.has_value() || (b.scalar_type() == at::kHalf && b.numel() == N), "bir_decode: bias must be f16 [N]");
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t M = x.size(0);
    at::Tensor y = at::empty({M, N}, x.options());
    at::Tensor part = S > 1 ? at::empty({S, mk ? MK_ROWS : ROWS, N}, x.options().dtype(at::kFloat)) : at::Tensor();
    unsigned *cnt = S > 1 ? counters(x.device().index(), at::cuda::getCurrentCUDAStream().stream(), N / 64) : nullptr;
    const uint8_t *base = reinterpret_cast<const uint8_t *>(weights.data_ptr());
    const size_t smem = static_cast<size_t>(STAGES) * ROWS * G * 2;
    const dim3 grid(static_cast<unsigned>(N / (64 * WARPS)), static_cast<unsigned>(S));
    auto stream = at::cuda::getCurrentCUDAStream();
    const __half *xa = reinterpret_cast<const __half *>(x.data_ptr<at::Half>());
    const uint4 *bp = reinterpret_cast<const uint4 *>(base), *sp = reinterpret_cast<const uint4 *>(base + bB);
    const uint2 *zp = reinterpret_cast<const uint2 *>(base + bB + nS * 16);
    float *pp = S > 1 ? part.data_ptr<float>() : nullptr;
    const __half *bb = bias.has_value() ? reinterpret_cast<const __half *>(b.data_ptr<at::Half>()) : nullptr;
    __half *yy = reinterpret_cast<__half *>(y.data_ptr<at::Half>());
    const int m = static_cast<int>(M), k = static_cast<int>(K), n = static_cast<int>(N), kl = static_cast<int>(K / S);
    if (mk) {
        const dim3 g2(static_cast<unsigned>(N / 64), static_cast<unsigned>(S));
        const int mt = (m + 15) / 16;
        const int dev = x.device().index();
        // variant 3: 4 warps (default), 5: 2 warps, 6: 8 warps, 7: 2 warps with prefetch 4 (experiments, see benchmarks/ops/bir_ab.py)
        if (variant == 5) launch_mk<2, 2>(mt, g2, dev, stream, xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        else if (variant == 6) launch_mk<8, 1>(mt, g2, dev, stream, xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        else if (variant == 8) launch_mk<4, 2, 2>(mt, g2, dev, stream, xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        else if (variant == 7) launch_mk<2, 4>(mt, g2, dev, stream, xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        else if (bits == 3) launch_mk<MK_WK, MK_PF, 1, 3>(mt, g2, dev, stream, xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        else launch_mk<MK_WK, MK_PF>(mt, g2, dev, stream, xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
    } else if (variant == 0)
        bir_gemm<<<grid, WARPS * 32, smem, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
    else if (variant == 2 && M <= 8 && bits == 3)
        bir_gemm_sw<false, 3><<<grid, WARPS * 32, 0, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
    else if (variant == 2 && M <= 8)
        bir_gemm_sw<false><<<grid, WARPS * 32, 0, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
    else if (variant == 2)
        bir_gemm_sw<true><<<grid, WARPS * 32, 0, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
    else if (M <= 8)
        bir_gemm_ar<false><<<grid, WARPS * 32, 0, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
    else
        bir_gemm_ar<true><<<grid, WARPS * 32, 0, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// The K split of bir_gemm_mk for a layer shape on a device, per row bucket (1..16, 17..32, 33..48, 49..64 rows; 0 = no plan): planners/bir_plan.py.
void bir_mk_plan_cuda(int64_t device, int64_t K, int64_t N, at::IntArrayRef splits) {
    TORCH_CHECK(splits.size() == 4, "bir_mk_plan: 4 splits (16 / 32 / 48 / 64 rows)");
    std::lock_guard<std::mutex> lock(mk_mu);
    mk_plans[{static_cast<int>(device), K, N}] = {splits[0], splits[1], splits[2], splits[3]};
}

// The tile of bir_gemm_pf for a layer shape on a device, per row bucket (see pf_bucket; 0 = no plan): planners/bir_plan.py.
void bir_pf_plan_cuda(int64_t device, int64_t K, int64_t N, at::IntArrayRef cfgs) {
    TORCH_CHECK(cfgs.size() == PF_BUCKETS, "bir_pf_plan: one tile per row bucket");
    std::array<int64_t, PF_BUCKETS> a{};
    for (int i = 0; i < PF_BUCKETS; ++i) {
        TORCH_CHECK(pf_cfg_ok(cfgs[i]), "bir_pf_plan: tile 0..6 + 8 * K split (0..16)");
        a[i] = cfgs[i];
    }
    std::lock_guard<std::mutex> lock(mk_mu);
    pf_plans[{static_cast<int>(device), K, N}] = a;
}
