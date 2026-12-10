// The register-B GEMM kernel of W4A16 / W3A16 layers with group size 128, for any number of rows (bir/gemm.cuh), and the ops around it:
// bir_repack (weights into the order of the mma fragments), bir_decode (x @ weights) and bir_plan (the grid per layer shape and row count).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <map>
#include <mutex>
#include <tuple>
#include <vector>

namespace {

#include "bir/common.cuh"

#include "bir/gemm.cuh"

#include "bir/repack.cuh"

// The grid of bir_gemm per layer shape and row bucket: the K split S and the height of a row block (T tiles of 16 rows), both measured by
// planners/bir_plan.py, which hands over S + 64 T per bucket with `bir_plan`. The upper edge of a bucket is the row count it was measured at; past the last
// one the row blocks alone fill the GPU (S = 1, T = 4).
constexpr int BUCKETS = 14;
constexpr int64_t BUCKET_ROWS[BUCKETS] = {8, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256, 384, 512};
constexpr double TARGET_BLOCKS_PER_SM = 3.0;             // what the rule without a plan aims at
constexpr int64_t PART_MAX_BYTES = int64_t(1) << 26;     // f32 partials of one split call

std::mutex plan_mu;
std::map<std::tuple<int, int64_t, int64_t>, std::array<int64_t, BUCKETS>> plans;       // (device, K, N) -> S + 64 T per bucket, 0: none

// without a plan: as many row blocks as BIR_ROWS-row blocks would need, about equally full (96 rows: 48 + 48, not 64 + 32)
int64_t tiles_rule(int64_t M) {
    const int64_t zb = (M + BIR_ROWS - 1) / BIR_ROWS;
    return ((M + 15) / 16 + zb - 1) / zb;
}

// the slice count (two or more 128-deep chunks per slice) whose grid is nearest, in ratio, to TARGET_BLOCKS_PER_SM blocks per SM
int64_t split_rule(int64_t K, int64_t N, int64_t zb, int64_t rows, int sms) {
    const int64_t chunks = K / G, per_slice = (N / (64 * BIR_NC)) * zb;
    const double want = TARGET_BLOCKS_PER_SM * sms;
    int64_t best = 1;
    double best_d = 1e30;
    for (int64_t s = 1; s <= chunks; ++s) {
        if (s > 1 && (chunks / s < 2 || s * zb * rows * N * 4 > PART_MAX_BYTES)) continue;
        const double blocks = static_cast<double>(per_slice * s), d = std::max(blocks / want, want / blocks);
        if (d < best_d) {
            best = s;
            best_d = d;
        }
    }
    return best;
}

// S and T of a call; a value the caller fixed (> 0) is kept
void choose_grid(int device, int64_t K, int64_t N, int64_t M, bool b3, int64_t &S, int64_t &T) {
    const int64_t rows16 = (M + 15) / 16;
    if (M > BUCKET_ROWS[BUCKETS - 1]) {
        if (S == 0) S = 1;
        if (T == 0) T = 4;
    } else {
        int64_t planned = 0;
        {
            std::lock_guard<std::mutex> lock(plan_mu);
            auto it = plans.find({device + (b3 ? 1000 : 0), K, N});          // plans of 3-bit layers are filed under device + 1000
            if (it != plans.end()) {
                int i = 0;
                while (M > BUCKET_ROWS[i]) ++i;
                planned = it->second[i];
            }
        }
        if (T == 0) T = planned / 64 > 0 ? planned / 64 : tiles_rule(M);
        if (S == 0 && planned % 64 > 0 && planned % 64 <= K / G) S = planned % 64;
    }
    T = std::min<int64_t>({T, rows16, BIR_ROWS / 16});
    if (S == 0) {
        int sms = 0;
        C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        S = split_rule(K, N, (rows16 + T - 1) / T, T * 16, sms);
    }
}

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

// bir_gemm for MT 16-row tiles. Shared memory: the staged activations (which the partial sums of the final reduction reuse); past 32 KiB, with
// the static shared memory of split_reduce on top, the kernel's limit is raised once per device.
template <int MT, int BITS>
void launch_gemm(dim3 grid, int dev, cudaStream_t stream, const __half *xa, const uint4 *bp, const uint4 *sp, const uint2 *zp, float *part,
                 unsigned *cnt, const __half *bb, __half *yy, int m, int k, int n) {
    const size_t smem = static_cast<size_t>(STAGES) * MT * 16 * G * 2;
    static std::atomic<bool> raised[64];
    if (smem >= 32 * 1024 && (dev >= 64 || !raised[dev].load())) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(bir_gemm<MT, BITS>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)));
        if (dev < 64) raised[dev].store(true);
    }
    bir_gemm<MT, BITS><<<grid, BIR_WK * BIR_NC * 32, smem, stream>>>(xa, bp, sp, zp, part, cnt, bb, yy, m, k, n);
}

template <int BITS, typename... Args>
void launch_bits(int mt, Args... args) {
    if (mt == 1) launch_gemm<1, BITS>(args...);
    else if (mt == 2) launch_gemm<2, BITS>(args...);
    else if (mt == 3) launch_gemm<3, BITS>(args...);
    else launch_gemm<4, BITS>(args...);
}

} // namespace

// Weights of the standard layout (packed [K, N/2] int8, low nibble = even column; scale [K/128, N] f16; zero [K/128, N] int8 0..15) in the layout of
// `bir_decode_cuda`: one flat tensor [Bp | Sp | Zp] (all of it 16-byte aligned). bits 3: the values are 0..7, 12 bytes per thread and k16 step
// instead of 16, and the tensor is int8 instead of uint8 (the decode op reads the bit width off the dtype).
at::Tensor bir_repack_cuda(const at::Tensor &packed, const at::Tensor &scale, const at::Tensor &zero, int64_t bits) {
    TORCH_CHECK(packed.is_cuda() && packed.scalar_type() == at::kChar && packed.is_contiguous() && packed.dim() == 2, "bir_repack: packed must be a contiguous int8 [K, N/2] CUDA tensor");
    const int64_t K = packed.size(0), N = packed.size(1) * 2;
    TORCH_CHECK(K % G == 0 && N % (64 * BIR_NC) == 0, "bir_repack: K % 128 and N % 128 must be 0");
    TORCH_CHECK(scale.scalar_type() == at::kHalf && scale.is_contiguous() && scale.size(0) == K / G && scale.size(1) == N, "bir_repack: scale must be f16 [K/128, N]");
    TORCH_CHECK(zero.scalar_type() == at::kChar && zero.is_contiguous() && zero.sizes() == scale.sizes(), "bir_repack: zero must be int8 [K/128, N]");
    TORCH_CHECK(bits == 3 || bits == 4, "bir_repack: bits 3 or 4");
    c10::cuda::CUDAGuard guard(packed.device());
    reserve_counters(packed.device().index());
    const int64_t nb64 = N / 64, nB = (K / 16) * nb64 * 32, nS = (K / G) * nb64 * 8;
    const int64_t bB = bits == 3 ? nB * 12 : nB * 16;            // bytes of the weights; scales and zeros follow
    at::Tensor out = at::empty({bB + nS * 16 + nS * 8}, packed.options().dtype(bits == 3 ? at::kChar : at::kByte));
    uint8_t *base = reinterpret_cast<uint8_t *>(out.data_ptr());
    const int threads = 256;
    const int64_t blocks = (std::max(nB, nS) + threads - 1) / threads;
    bir_repack<<<static_cast<unsigned>(blocks), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t *>(packed.data_ptr<int8_t>()), reinterpret_cast<const __half *>(scale.data_ptr<at::Half>()),
        reinterpret_cast<const uint8_t *>(zero.data_ptr<int8_t>()), reinterpret_cast<uint4 *>(base), reinterpret_cast<uint4 *>(base + bB),
        reinterpret_cast<uint2 *>(base + bB + nS * 16), static_cast<int>(K), static_cast<int>(N), static_cast<int>(bits));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// x [M, K] f16 @ the repacked weights of `bir_repack_cuda` (any shape, may be padded at the end): f16 [M, N], + bias [N] f16 when given. S: K in S <= K / 128
// slices; tiles: row blocks of 16 * tiles <= 64 rows; 0 = the planned value for the shape and row count (the rules when there is no plan).
at::Tensor bir_decode_cuda(const at::Tensor &x, const at::Tensor &weights, int64_t K, int64_t N, int64_t S, const c10::optional<at::Tensor> &bias,
                           int64_t tiles) {
    const int bits = weights.scalar_type() == at::kChar ? 3 : 4;
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() == 2 && x.size(1) == K && x.size(0) >= 1,
                "bir_decode: x must be a contiguous f16 [M, K] CUDA tensor");
    TORCH_CHECK(K % G == 0 && N % (64 * BIR_NC) == 0 && S >= 0 && tiles >= 0, "bir_decode: bad K / N / S / tiles");
    const int64_t nb64 = N / 64, nB = (K / 16) * nb64 * 32, nS = (K / G) * nb64 * 8;
    const int64_t bB = bits == 3 ? nB * 12 : nB * 16;
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.numel() >= bB + nS * 24, "bir_decode: weights are not those of bir_repack for this K, N");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(weights.data_ptr()) & 15) == 0, "bir_decode: unaligned");
    const at::Tensor b = bias.has_value() ? bias->contiguous() : at::Tensor();
    TORCH_CHECK(!bias.has_value() || (b.scalar_type() == at::kHalf && b.numel() == N), "bir_decode: bias must be f16 [N]");
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t M = x.size(0);
    const int dev = x.device().index();
    int64_t T = tiles;
    choose_grid(dev, K, N, M, bits == 3, S, T);
    TORCH_CHECK(S <= K / G, "bir_decode: bad K / N / S");
    const int mt = static_cast<int>(T);
    const int64_t zb = ((M + 15) / 16 + T - 1) / T;
    at::Tensor y = at::empty({M, N}, x.options());
    at::Tensor part = S > 1 ? at::empty({S * zb, T * 16, N}, x.options().dtype(at::kFloat)) : at::Tensor();
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    unsigned *cnt = S > 1 ? counters(dev, stream, (N / (64 * BIR_NC)) * zb) : nullptr;
    const uint8_t *base = reinterpret_cast<const uint8_t *>(weights.data_ptr());
    const uint4 *bp = reinterpret_cast<const uint4 *>(base), *sp = reinterpret_cast<const uint4 *>(base + bB);
    const uint2 *zp = reinterpret_cast<const uint2 *>(base + bB + nS * 16);
    const __half *xa = reinterpret_cast<const __half *>(x.data_ptr<at::Half>());
    const __half *bb = bias.has_value() ? reinterpret_cast<const __half *>(b.data_ptr<at::Half>()) : nullptr;
    __half *yy = reinterpret_cast<__half *>(y.data_ptr<at::Half>());
    float *pp = S > 1 ? part.data_ptr<float>() : nullptr;
    const dim3 grid(static_cast<unsigned>(N / (64 * BIR_NC)), static_cast<unsigned>(S), static_cast<unsigned>(zb));
    const int m = static_cast<int>(M), k = static_cast<int>(K), n = static_cast<int>(N);
    if (bits == 3)
        launch_bits<3>(mt, grid, dev, stream, xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n);
    else
        launch_bits<4>(mt, grid, dev, stream, xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// The grids of a layer shape on a device, S + 64 T per row bucket (see BUCKET_ROWS; 0 = no plan): planners/bir_plan.py.
void bir_plan_cuda(int64_t device, int64_t K, int64_t N, at::IntArrayRef grids) {
    TORCH_CHECK(grids.size() == BUCKETS, "bir_plan: one S + 64 T per row bucket");
    std::array<int64_t, BUCKETS> a{};
    std::copy(grids.begin(), grids.end(), a.begin());
    std::lock_guard<std::mutex> lock(plan_mu);
    plans[{static_cast<int>(device), K, N}] = a;
}
