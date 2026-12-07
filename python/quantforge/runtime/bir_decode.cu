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

constexpr int G = 128;     // quantisation group = the K chunk of one pipeline step
constexpr int WARPS = 2;   // 64 columns per warp
constexpr int STAGES = 3;  // cp.async depth of the activations
constexpr int PF = 4;      // B prefetch distance, in k16 steps
constexpr int ROWS = 16;

__device__ __forceinline__ void cp_async16(void *smem, const void *gmem, bool valid) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    int size = valid ? 16 : 0;       // 0 bytes read: the 16 destination bytes are zero
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                              : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}
__device__ __forceinline__ void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                              : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                              : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t hsub2u(uint32_t a, uint32_t b) {
    uint32_t r; asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t hadd2u(uint32_t a, uint32_t b) {
    uint32_t r; asm("add.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
    uint32_t r; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b)); return r;
}
// (q - z) * s of the two nibbles selected by 0x000F000F of (w >> sh): half2 (1024 + q0, 1024 + q1) - (1024 + z), times the scale
__device__ __forceinline__ uint32_t dq(uint32_t w, int sh, uint32_t zt, uint32_t s2) {
    uint32_t v = ((w >> sh) & 0x000F000Fu) | 0x64006400u;
    return hmul2u(hsub2u(v, zt), s2);
}

// S > 1, after this block stored its partials: the last block of the column strip adds the S partials (+ bias) and writes y as f16. Not
// inlined: inlined, it changes how the compiler schedules the main loop of the kernels (bir_gemm_sw, 1536x17920 warm: 27.4 us instead of 23.5).
// COLS columns per block, PROWS rows per slice of `part`, NT threads.
template <int COLS = 64 * WARPS, int PROWS = ROWS, int NT = WARPS * 32>
__device__ __noinline__ void split_reduce(const float *__restrict__ part, unsigned *__restrict__ cnt, const __half *__restrict__ bias,
                                             __half *__restrict__ y, int rows, int N) {
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned old = atomicAdd(cnt + blockIdx.x, 1u);
        last = (old == gridDim.y - 1);
        if (last) cnt[blockIdx.x] = 0;                     // ready for the next call (the S - 1 others have already counted)
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int S = gridDim.y, c0 = blockIdx.x * COLS;
    // four columns per thread (float4), the S loads of a group of four slices issued together: the latency of this tail is on the critical path
    for (int i = threadIdx.x; i < rows * (COLS / 4); i += NT) {
        const int m = i / (COLS / 4), col = c0 + (i % (COLS / 4)) * 4;
        const float *src = part + static_cast<size_t>(m) * N + col;
        const size_t sstride = static_cast<size_t>(PROWS) * N;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        int sl = 0;
        for (; sl + 4 <= S; sl += 4) {
            float4 p[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) p[u] = __ldcg(reinterpret_cast<const float4 *>(src + (sl + u) * sstride));
#pragma unroll
            for (int u = 0; u < 4; ++u) { v.x += p[u].x; v.y += p[u].y; v.z += p[u].z; v.w += p[u].w; }
        }
        for (; sl < S; ++sl) {
            float4 p = __ldcg(reinterpret_cast<const float4 *>(src + sl * sstride));
            v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        if (bias != nullptr) {
            v.x += __half2float(bias[col]); v.y += __half2float(bias[col + 1]); v.z += __half2float(bias[col + 2]); v.w += __half2float(bias[col + 3]);
        }
        __half2 *dst = reinterpret_cast<__half2 *>(y + static_cast<size_t>(m) * N + col);
        dst[0] = __floats2half2_rn(v.x, v.y);
        dst[1] = __floats2half2_rn(v.z, v.w);
    }
}

// y = the sum over the K slices of acc (+ bias), f16; see bir_gemm.
__device__ __forceinline__ void epilogue(float (&acc)[8][4], int nb, int lane, float *__restrict__ part, unsigned *__restrict__ cnt,
                                         const __half *__restrict__ bias, __half *__restrict__ y, int rows, int N) {
    const int row = lane / 4;
    if (gridDim.y == 1) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int col = nb * 64 + j * 8 + (lane % 4) * 2;
            float b0 = 0.f, b1 = 0.f;
            if (bias != nullptr) { b0 = __half2float(bias[col]); b1 = __half2float(bias[col + 1]); }
            if (row < rows)
                *reinterpret_cast<__half2 *>(y + static_cast<size_t>(row) * N + col) = __floats2half2_rn(acc[j][0] + b0, acc[j][1] + b1);
            if (row + 8 < rows)
                *reinterpret_cast<__half2 *>(y + static_cast<size_t>(row + 8) * N + col) = __floats2half2_rn(acc[j][2] + b0, acc[j][3] + b1);
        }
        return;
    }
    float *out = part + static_cast<size_t>(blockIdx.y) * ROWS * N;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int col = nb * 64 + j * 8 + (lane % 4) * 2;
        if (row < rows) *reinterpret_cast<float2 *>(out + static_cast<size_t>(row) * N + col) = make_float2(acc[j][0], acc[j][1]);
        if (row + 8 < rows) *reinterpret_cast<float2 *>(out + static_cast<size_t>(row + 8) * N + col) = make_float2(acc[j][2], acc[j][3]);
    }
    split_reduce<>(part, cnt, bias, y, rows, N);
}

// grid (N / (64 * WARPS), S), block WARPS * 32. S == 1: y (+ bias) is written as f16 straight from the accumulators. S > 1: every slice writes
// its f32 partial sums to part [S][16][N]; the last block of a column strip to finish (counter cnt[blockIdx.x], which it puts back to 0) adds
// the S partials (+ bias) and writes y: no second kernel, deterministic (the S partials are always added in slice order).
__global__ void __launch_bounds__(WARPS * 32)
bir_gemm(const __half *__restrict__ A, const uint4 *__restrict__ Bp, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp,
         float *__restrict__ part, unsigned *__restrict__ cnt, const __half *__restrict__ bias, __half *__restrict__ y, int rows, int K,
         int N, int klen) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int STAGE_BYTES = ROWS * G * 2;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nblocks64 = N / 64;
    const int nb = blockIdx.x * WARPS + warp;          // this warp's 64-column strip
    const int k_begin = blockIdx.y * klen, nchunks = klen / G;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;

    auto stage_A = [&](int chunk, int buf) {
        uint8_t *dst = smem + buf * STAGE_BYTES;
        const __half *src = A + k_begin + chunk * G;
        for (int i = threadIdx.x; i < ROWS * (G / 8); i += WARPS * 32) {
            int row = i / (G / 8), seg = i % (G / 8);
            bool ok = row < rows;
            cp_async16(dst + row * (G * 2) + ((seg ^ (row & 7)) * 16), ok ? src + static_cast<size_t>(row) * K + seg * 8 : A, ok);
        }
    };
#pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < nchunks) stage_A(s, s);
        cp_commit();
    }

    const int nsteps = nchunks * (G / 16);
    const size_t bstride = static_cast<size_t>(nblocks64) * 32;     // uint4 per k16 row of strips
    const uint4 *bptr = Bp + static_cast<size_t>(k_begin / 16) * bstride + static_cast<size_t>(nb) * 32 + lane;
    uint4 bring[PF];
#pragma unroll
    for (int p = 0; p < PF; ++p) bring[p] = (p < nsteps) ? __ldg(bptr + static_cast<size_t>(p) * bstride) : make_uint4(0, 0, 0, 0);

    const size_t sidx = static_cast<size_t>(k_begin / G) * nblocks64 * 8 + static_cast<size_t>(nb) * 8 + lane / 4;
    uint4 sc_next = __ldg(Sp + sidx);
    uint2 zr_next = __ldg(Zp + sidx);

    for (int c = 0; c < nchunks; ++c) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            int nxt = c + STAGES - 1;
            if (nxt < nchunks) stage_A(nxt, nxt % STAGES);
            cp_commit();
        }
        uint32_t s2[8], zt[8];
        {
            uint32_t sw[4] = {sc_next.x, sc_next.y, sc_next.z, sc_next.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t half_bits = (sw[j / 2] >> ((j & 1) * 16)) & 0xFFFFu;
                s2[j] = half_bits | (half_bits << 16);
            }
            uint32_t zw[2] = {zr_next.x, zr_next.y};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t z = (zw[j / 4] >> ((j % 4) * 8)) & 0xFFu;
                uint32_t h = 0x6400u | z;
                zt[j] = h | (h << 16);
            }
        }
        if (c + 1 < nchunks) {
            sc_next = __ldg(Sp + sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
            zr_next = __ldg(Zp + sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
        }
        const uint8_t *abuf = smem + (c % STAGES) * STAGE_BYTES;

#pragma unroll
        for (int ks = 0; ks < G / 16; ++ks) {
            const int step = c * (G / 16) + ks;
            uint4 b = bring[ks % PF];
            if (step + PF < nsteps) bring[ks % PF] = __ldg(bptr + static_cast<size_t>(step + PF) * bstride);
            uint32_t w[4] = {b.x, b.y, b.z, b.w};
            uint32_t bf[8][2];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                bf[2 * t][0] = dq(w[t], 0, zt[2 * t], s2[2 * t]);
                bf[2 * t][1] = dq(w[t], 4, zt[2 * t], s2[2 * t]);
                bf[2 * t + 1][0] = dq(w[t], 8, zt[2 * t + 1], s2[2 * t + 1]);
                bf[2 * t + 1][1] = dq(w[t], 12, zt[2 * t + 1], s2[2 * t + 1]);
            }
            uint32_t a[4];
            int row = (lane & 7) + ((lane >> 3) & 1) * 8;
            int seg = ks * 2 + (lane >> 4);
            ldsm4(a[0], a[1], a[2], a[3], abuf + row * (G * 2) + ((seg ^ (row & 7)) * 16));
#pragma unroll
            for (int j = 0; j < 8; ++j) mma16816(acc[j], a, bf[j][0], bf[j][1]);
        }
    }
    cp_wait<0>();

    epilogue(acc, nb, lane, part, cnt, bias, y, rows, N);
}

// Variant 1 ("register A"): the K order inside every 64-wide K block is permuted, the same way in the activations' reading and in the repacked
// weights (bir_repack, variant 1): physical k = 16 * (lane % 4) + 4 * step + {0, 1, 2, 3} for the mma's k = {2c, 2c+1, 2c+8, 2c+9} of step
// 0..3. Each thread then reads 32 contiguous bytes of its rows of A per 64 K (coalesced, 128 B per row and warp) straight into the mma A
// operands: no shared memory, no barrier, no ldmatrix; with at most 8 rows the upper half of the tile is not read at all (HI = false).
template <bool HI>
__global__ void __launch_bounds__(WARPS * 32)
bir_gemm_ar(const __half *__restrict__ A, const uint4 *__restrict__ Bp, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp,
            float *__restrict__ part, unsigned *__restrict__ cnt, const __half *__restrict__ bias, __half *__restrict__ y, int rows, int K,
            int N, int klen) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nblocks64 = N / 64;
    const int nb = blockIdx.x * WARPS + warp;
    const int k_begin = blockIdx.y * klen, nchunks = klen / G;
    const int r = lane / 4, tq = lane % 4;

    float acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[j][e] = 0.f;

    const bool lo_ok = r < rows, hi_ok = HI && (r + 8 < rows);
    const uint4 *alo = reinterpret_cast<const uint4 *>(A + static_cast<size_t>(lo_ok ? r : 0) * K + k_begin + 16 * tq);
    const uint4 *ahi = reinterpret_cast<const uint4 *>(A + static_cast<size_t>(hi_ok ? r + 8 : 0) * K + k_begin + 16 * tq);
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    // A of one 64-K block: [0..1] row r, [2..3] row r + 8; one block ahead
    auto load_a = [&](int kb, uint4 (&d)[4]) {
        d[0] = lo_ok ? __ldg(alo + kb * 8) : z4;
        d[1] = lo_ok ? __ldg(alo + kb * 8 + 1) : z4;
        if (HI) {
            d[2] = hi_ok ? __ldg(ahi + kb * 8) : z4;
            d[3] = hi_ok ? __ldg(ahi + kb * 8 + 1) : z4;
        }
    };
    const int nkb = nchunks * 2;
    uint4 an[4] = {z4, z4, z4, z4};
    load_a(0, an);

    const int nsteps = nchunks * (G / 16);
    const size_t bstride = static_cast<size_t>(nblocks64) * 32;
    const uint4 *bptr = Bp + static_cast<size_t>(k_begin / 16) * bstride + static_cast<size_t>(nb) * 32 + lane;
    uint4 bring[PF];
#pragma unroll
    for (int p = 0; p < PF; ++p) bring[p] = (p < nsteps) ? __ldg(bptr + static_cast<size_t>(p) * bstride) : z4;

    const size_t sidx = static_cast<size_t>(k_begin / G) * nblocks64 * 8 + static_cast<size_t>(nb) * 8 + lane / 4;
    uint4 sc_next = __ldg(Sp + sidx);
    uint2 zr_next = __ldg(Zp + sidx);

    for (int c = 0; c < nchunks; ++c) {
        uint32_t s2[8], zt[8];
        {
            uint32_t sw[4] = {sc_next.x, sc_next.y, sc_next.z, sc_next.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t half_bits = (sw[j / 2] >> ((j & 1) * 16)) & 0xFFFFu;
                s2[j] = half_bits | (half_bits << 16);
            }
            uint32_t zw[2] = {zr_next.x, zr_next.y};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t h = 0x6400u | ((zw[j / 4] >> ((j % 4) * 8)) & 0xFFu);
                zt[j] = h | (h << 16);
            }
        }
        if (c + 1 < nchunks) {
            sc_next = __ldg(Sp + sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
            zr_next = __ldg(Zp + sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kb = c * 2 + h;
            uint4 ac[4] = {an[0], an[1], HI ? an[2] : z4, HI ? an[3] : z4};
            if (kb + 1 < nkb) load_a(kb + 1, an);
            const uint32_t alw[8] = {ac[0].x, ac[0].y, ac[0].z, ac[0].w, ac[1].x, ac[1].y, ac[1].z, ac[1].w};
            const uint32_t ahw[8] = {ac[2].x, ac[2].y, ac[2].z, ac[2].w, ac[3].x, ac[3].y, ac[3].z, ac[3].w};
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int ks = h * 4 + st, step = c * (G / 16) + ks;
                uint4 b = bring[ks % PF];
                if (step + PF < nsteps) bring[ks % PF] = __ldg(bptr + static_cast<size_t>(step + PF) * bstride);
                uint32_t w[4] = {b.x, b.y, b.z, b.w};
                uint32_t bf[8][2];
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    bf[2 * t][0] = dq(w[t], 0, zt[2 * t], s2[2 * t]);
                    bf[2 * t][1] = dq(w[t], 4, zt[2 * t], s2[2 * t]);
                    bf[2 * t + 1][0] = dq(w[t], 8, zt[2 * t + 1], s2[2 * t + 1]);
                    bf[2 * t + 1][1] = dq(w[t], 12, zt[2 * t + 1], s2[2 * t + 1]);
                }
                const uint32_t a[4] = {alw[2 * st], HI ? ahw[2 * st] : 0u, alw[2 * st + 1], HI ? ahw[2 * st + 1] : 0u};
#pragma unroll
                for (int j = 0; j < 8; ++j) mma16816(acc[j], a, bf[j][0], bf[j][1]);
            }
        }
    }
    epilogue(acc, nb, lane, part, cnt, bias, y, rows, N);
}

// Variant 2 ("swapped"): same weights as variant 1 (K permuted), but the mma computes y^T = W^T x^T: the dequantised weights are the A operand
// (16 output columns x k16, four registers straight from the dequantisation) and the activations the B operand (k16 x 8 rows, two consecutive
// words of the permuted 32-byte read: no register moves). Up to 8 rows fill the n = 8 of the mma exactly, so it takes half the mma of the
// other variants; 9..16 rows take a second B operand (HI).
template <bool HI>
__global__ void __launch_bounds__(WARPS * 32)
bir_gemm_sw(const __half *__restrict__ A, const uint4 *__restrict__ Bp, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp,
            float *__restrict__ part, unsigned *__restrict__ cnt, const __half *__restrict__ bias, __half *__restrict__ y, int rows, int K,
            int N, int klen) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nblocks64 = N / 64;
    const int nb = blockIdx.x * WARPS + warp;
    const int k_begin = blockIdx.y * klen, nchunks = klen / G;
    const int r = lane / 4, tq = lane % 4;
    constexpr int NH = HI ? 2 : 1;

    float acc[NH][4][4];
#pragma unroll
    for (int h = 0; h < NH; ++h)
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[h][t][e] = 0.f;

    const bool lo_ok = r < rows, hi_ok = HI && (r + 8 < rows);
    const uint4 *alo = reinterpret_cast<const uint4 *>(A + static_cast<size_t>(lo_ok ? r : 0) * K + k_begin + 16 * tq);
    const uint4 *ahi = reinterpret_cast<const uint4 *>(A + static_cast<size_t>(hi_ok ? r + 8 : 0) * K + k_begin + 16 * tq);
    const uint4 z4 = make_uint4(0, 0, 0, 0);
    auto load_a = [&](int kb, uint4 (&d)[2 * NH]) {
        d[0] = lo_ok ? __ldg(alo + kb * 8) : z4;
        d[1] = lo_ok ? __ldg(alo + kb * 8 + 1) : z4;
        if (HI) {
            d[2 % (2 * NH)] = hi_ok ? __ldg(ahi + kb * 8) : z4;
            d[3 % (2 * NH)] = hi_ok ? __ldg(ahi + kb * 8 + 1) : z4;
        }
    };
    const int nkb = nchunks * 2;
    uint4 an[2 * NH];
    load_a(0, an);

    const int nsteps = nchunks * (G / 16);
    const size_t bstride = static_cast<size_t>(nblocks64) * 32;
    const uint4 *bptr = Bp + static_cast<size_t>(k_begin / 16) * bstride + static_cast<size_t>(nb) * 32 + lane;
    uint4 bring[PF];
#pragma unroll
    for (int p = 0; p < PF; ++p) bring[p] = (p < nsteps) ? __ldg(bptr + static_cast<size_t>(p) * bstride) : z4;

    const size_t sidx = static_cast<size_t>(k_begin / G) * nblocks64 * 8 + static_cast<size_t>(nb) * 8 + lane / 4;
    uint4 sc_next = __ldg(Sp + sidx);
    uint2 zr_next = __ldg(Zp + sidx);

    for (int c = 0; c < nchunks; ++c) {
        uint32_t s2[8], zt[8];
        {
            uint32_t sw[4] = {sc_next.x, sc_next.y, sc_next.z, sc_next.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t half_bits = (sw[j / 2] >> ((j & 1) * 16)) & 0xFFFFu;
                s2[j] = half_bits | (half_bits << 16);
            }
            uint32_t zw[2] = {zr_next.x, zr_next.y};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t h = 0x6400u | ((zw[j / 4] >> ((j % 4) * 8)) & 0xFFu);
                zt[j] = h | (h << 16);
            }
        }
        if (c + 1 < nchunks) {
            sc_next = __ldg(Sp + sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
            zr_next = __ldg(Zp + sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int kb = c * 2 + h;
            uint4 ac[2 * NH];
#pragma unroll
            for (int i = 0; i < 2 * NH; ++i) ac[i] = an[i];
            if (kb + 1 < nkb) load_a(kb + 1, an);
#pragma unroll
            for (int st = 0; st < 4; ++st) {
                const int ks = h * 4 + st, step = c * (G / 16) + ks;
                uint4 b = bring[ks % PF];
                if (step + PF < nsteps) bring[ks % PF] = __ldg(bptr + static_cast<size_t>(step + PF) * bstride);
                const uint32_t w[4] = {b.x, b.y, b.z, b.w};
                // activations of step st: words 2 st, 2 st + 1 of the 32 bytes (row r; row r + 8)
                uint32_t xb[NH][2];
#pragma unroll
                for (int hh = 0; hh < NH; ++hh) {
                    const uint4 q0 = ac[2 * hh], q1 = ac[2 * hh + 1];
                    const uint32_t ws[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
                    xb[hh][0] = ws[2 * st];
                    xb[hh][1] = ws[2 * st + 1];
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    // columns 16 t + g (n-tile 2 t) and 16 t + 8 + g (n-tile 2 t + 1); k pairs (2c, 2c+1) and (2c+8, 2c+9)
                    const uint32_t wa[4] = {dq(w[t], 0, zt[2 * t], s2[2 * t]), dq(w[t], 8, zt[2 * t + 1], s2[2 * t + 1]), dq(w[t], 4, zt[2 * t], s2[2 * t]),
                                            dq(w[t], 12, zt[2 * t + 1], s2[2 * t + 1])};
#pragma unroll
                    for (int hh = 0; hh < NH; ++hh) mma16816(acc[hh][t], wa, xb[hh][0], xb[hh][1]);
                }
            }
        }
    }

    // acc[hh][t]: e = 0, 1: column 16 t + g, rows 2 c, 2 c + 1 (+ 8 hh); e = 2, 3: column 16 t + 8 + g
    const int g = lane / 4;
    if (gridDim.y == 1) {
#pragma unroll
        for (int hh = 0; hh < NH; ++hh)
#pragma unroll
            for (int t = 0; t < 4; ++t)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int col = nb * 64 + 16 * t + 8 * (e / 2) + g, row = 8 * hh + 2 * tq + (e & 1);
                    if (row < rows) y[static_cast<size_t>(row) * N + col] = __float2half_rn(acc[hh][t][e] + (bias != nullptr ? __half2float(bias[col]) : 0.f));
                }
        return;
    }
    float *out = part + static_cast<size_t>(blockIdx.y) * ROWS * N;
#pragma unroll
    for (int hh = 0; hh < NH; ++hh)
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int col = nb * 64 + 16 * t + 8 * (e / 2) + g, row = 8 * hh + 2 * tq + (e & 1);
                if (row < rows) out[static_cast<size_t>(row) * N + col] = acc[hh][t][e];
            }
    split_reduce<>(part, cnt, bias, y, rows, N);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Medium batches (17..64 rows; also usable from 1 row): the weights of bir_repack variant 1 (the layout the decode op keeps), one 64-column
// strip per block and the K steps of the block split over its MK_WK warps (warp wk takes the k16 steps wk, wk + MK_WK, ... of every 128-deep
// chunk): Marlin's in-block K split, which keeps MK_WK warps issuing on a strip where one warp per strip (bir_gemm) stalls on latency.
// The activations of a chunk ([MT * 16 rows, 128] f16) are staged once in shared memory (cp.async, 8-byte pieces) in the K order of the
// permuted weights: piece p (original k 4p .. 4p + 3) goes to k16 step 4 (p / 16) + p % 4, slot (p / 4) % 4, so the mma A fragment of a
// thread is one 8-byte read per 8 rows; the 16-byte segments are XOR-swizzled by row so that the reads of a half warp hit distinct banks.
// The MK_WK partial sums are added in shared memory at the end; K slices (gridDim.y) as in bir_gemm. Prototype: benchmarks/proto/bir_m64.cu
// (RTX 3090, 64 x 4096 x 4096: 48.1 us against Marlin's 49.2).
constexpr int MK_WK = 4;      // warps per block
constexpr int MK_PF = 2;      // B prefetch distance, in this warp's k16 steps
constexpr int MK_ROWS = 64;   // rows of a slice of the split-K partials

__device__ __forceinline__ void cp_async8(void *smem, const void *gmem, bool valid) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    int size = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

// byte offset in a staged row (256 bytes) of slot tq of k16 step ks
__device__ __forceinline__ int mk_off(int row, int ks, int tq) { return (((2 * ks + (tq >> 1)) ^ ((row & 3) << 1)) << 4) + ((tq & 1) << 3); }

template <int MT>
__global__ void __launch_bounds__(MK_WK * 32)
bir_gemm_mk(const __half *__restrict__ A, const uint4 *__restrict__ Bp, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp,
            float *__restrict__ part, unsigned *__restrict__ cnt, const __half *__restrict__ bias, __half *__restrict__ y, int rows, int K,
            int N, int klen) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int M = MT * 16, NT = MK_WK * 32, SPW = 8 / MK_WK, STAGE_BYTES = M * G * 2;
    static_assert(8 % MK_WK == 0 && SPW % MK_PF == 0, "MK_WK must divide 8 and MK_PF the steps of a warp per chunk");
    const int wk = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nblocks64 = N / 64, nb = blockIdx.x;
    const int k_begin = blockIdx.y * klen, nchunks = klen / G;

    float acc[MT][8][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    // 32 pieces of 8 bytes per row and 128 threads: thread (wk, lane) copies piece `lane` of rows wk, wk + 4, ...; its offset in a staged
    // row is the same for all of them (row & 3 == wk), so the copy loop is one address step per row
    static_assert(NT == 4 * (G / 4), "one piece per thread and row group of 4");
    const int st_off = mk_off(wk, 4 * (lane / 16) + lane % 4, (lane / 4) % 4);
    const __half *st_src = A + k_begin + 4 * lane + static_cast<size_t>(wk) * K;
    auto stage_A = [&](int chunk, int buf) {
        uint8_t *dst = smem + buf * STAGE_BYTES + wk * (G * 2) + st_off;
        const __half *src = st_src + chunk * G;
#pragma unroll
        for (int r = 0; r < M / 4; ++r) {
            const bool ok = wk + 4 * r < rows;
            cp_async8(dst + r * 4 * (G * 2), ok ? src + static_cast<size_t>(4 * r) * K : A, ok);
        }
    };
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < nchunks) stage_A(st, st);
        cp_commit();
    }

    const int nsteps = nchunks * SPW;                              // this warp's steps: chunk c, j = 0 .. SPW - 1 -> k16 step 8 c + j MK_WK + wk
    const size_t bstride = static_cast<size_t>(nblocks64) * 32;
    const uint4 *bptr = Bp + (static_cast<size_t>(k_begin / 16) + wk) * bstride + static_cast<size_t>(nb) * 32 + lane;
    auto baddr = [&](int t) { return bptr + static_cast<size_t>((t / SPW) * 8 + (t % SPW) * MK_WK) * bstride; };
    uint4 bring[MK_PF];
#pragma unroll
    for (int p = 0; p < MK_PF; ++p) bring[p] = (p < nsteps) ? __ldg(baddr(p)) : make_uint4(0, 0, 0, 0);

    const size_t sidx = static_cast<size_t>(k_begin / G) * nblocks64 * 8 + static_cast<size_t>(nb) * 8 + lane / 4;
    uint4 sc_next = __ldg(Sp + sidx);
    uint2 zr_next = __ldg(Zp + sidx);
    const int g = lane / 4, tq = lane % 4;

    for (int c = 0; c < nchunks; ++c) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nxt = c + STAGES - 1;
            if (nxt < nchunks) stage_A(nxt, nxt % STAGES);
            cp_commit();
        }
        uint32_t s2[8], zt[8];
        {
            const uint32_t sw[4] = {sc_next.x, sc_next.y, sc_next.z, sc_next.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t half_bits = (sw[j / 2] >> ((j & 1) * 16)) & 0xFFFFu;
                s2[j] = half_bits | (half_bits << 16);
            }
            const uint32_t zw[2] = {zr_next.x, zr_next.y};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t h = 0x6400u | ((zw[j / 4] >> ((j % 4) * 8)) & 0xFFu);
                zt[j] = h | (h << 16);
            }
        }
        if (c + 1 < nchunks) {
            sc_next = __ldg(Sp + sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
            zr_next = __ldg(Zp + sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
        }
        const uint8_t *abuf = smem + (c % STAGES) * STAGE_BYTES;
#pragma unroll
        for (int j = 0; j < SPW; ++j) {
            const int t = c * SPW + j, ks = j * MK_WK + wk;
            const uint4 b = bring[j % MK_PF];
            if (t + MK_PF < nsteps) bring[j % MK_PF] = __ldg(baddr(t + MK_PF));
            const uint32_t w[4] = {b.x, b.y, b.z, b.w};
            uint32_t bf[8][2];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                bf[2 * q][0] = dq(w[q], 0, zt[2 * q], s2[2 * q]);
                bf[2 * q][1] = dq(w[q], 4, zt[2 * q], s2[2 * q]);
                bf[2 * q + 1][0] = dq(w[q], 8, zt[2 * q + 1], s2[2 * q + 1]);
                bf[2 * q + 1][1] = dq(w[q], 12, zt[2 * q + 1], s2[2 * q + 1]);
            }
            const int off = mk_off(g, ks, tq);                     // rows g + 16 mt and g + 8 + 16 mt have the same row & 3
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint2 lo = *reinterpret_cast<const uint2 *>(abuf + (mt * 16 + g) * (G * 2) + off);
                const uint2 hi = *reinterpret_cast<const uint2 *>(abuf + (mt * 16 + g + 8) * (G * 2) + off);
                const uint32_t a[4] = {lo.x, hi.x, lo.y, hi.y};
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) mma16816(acc[mt][jj], a, bf[jj][0], bf[jj][1]);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    // the MK_WK partial sums of a 16-row tile are added in shared memory, then warp 0 writes y (one slice) or its partials (S slices)
    float *red = reinterpret_cast<float *>(smem);                  // [MK_WK - 1][32 values][32 lanes]
    float *out = gridDim.y == 1 ? nullptr : part + static_cast<size_t>(blockIdx.y) * MK_ROWS * N;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (wk > 0) {
            float *dst = red + static_cast<size_t>(wk - 1) * 32 * 32 + lane;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj)
#pragma unroll
                for (int e = 0; e < 4; ++e) dst[(jj * 4 + e) * 32] = acc[mt][jj][e];
        }
        __syncthreads();
        if (wk == 0) {
#pragma unroll
            for (int r = 0; r < MK_WK - 1; ++r) {
                const float *src = red + static_cast<size_t>(r) * 32 * 32 + lane;
#pragma unroll
                for (int jj = 0; jj < 8; ++jj)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mt][jj][e] += src[(jj * 4 + e) * 32];
            }
            const int row = mt * 16 + g;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                const int col = nb * 64 + jj * 8 + tq * 2;
                if (out == nullptr) {
                    float b0 = 0.f, b1 = 0.f;
                    if (bias != nullptr) { b0 = __half2float(bias[col]); b1 = __half2float(bias[col + 1]); }
                    if (row < rows)
                        *reinterpret_cast<__half2 *>(y + static_cast<size_t>(row) * N + col) = __floats2half2_rn(acc[mt][jj][0] + b0, acc[mt][jj][1] + b1);
                    if (row + 8 < rows)
                        *reinterpret_cast<__half2 *>(y + static_cast<size_t>(row + 8) * N + col) = __floats2half2_rn(acc[mt][jj][2] + b0, acc[mt][jj][3] + b1);
                } else {
                    if (row < rows) *reinterpret_cast<float2 *>(out + static_cast<size_t>(row) * N + col) = make_float2(acc[mt][jj][0], acc[mt][jj][1]);
                    if (row + 8 < rows) *reinterpret_cast<float2 *>(out + static_cast<size_t>(row + 8) * N + col) = make_float2(acc[mt][jj][2], acc[mt][jj][3]);
                }
            }
        }
        __syncthreads();
    }
    if (out != nullptr) split_reduce<64, MK_ROWS, MK_WK * 32>(part, cnt, bias, y, rows, N);
}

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

int64_t mk_choose(int device, int64_t K, int64_t N, int64_t M) {
    {
        std::lock_guard<std::mutex> lock(mk_mu);
        auto it = mk_plans.find({device, K, N});
        if (it != mk_plans.end()) {
            const int64_t s = it->second[std::min<int64_t>(3, (M - 1) / 16)];
            if (s > 0 && (K / G) % s == 0) return s;
        }
    }
    int sms = 0;
    C10_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return mk_splits(K, N, sms);
}

// ------------------------------------------------------------------------------------------------------------------------------------------
// Prefill (any number of rows) from the same weights (bir_repack variant 1), so that a layer can keep only those. A block is PF_WM x WN
// warps; warp (wm, wn) computes MT * 16 rows x one 64-column strip and dequantises each k16 step of its strip once for its MT row tiles (no
// K split: there are enough row x column tiles). The activations of a chunk ([PF_WM * MT * 16 rows, 128]) are staged as in bir_gemm_mk
// (same permuted order and swizzle); y (+ bias) is written as f16 from the accumulators. Dequantisation as Marlin's: lop3 with immediates,
// the high nibble of a byte through x 1/16 (exact), one shift per word (RTX 4050, 4096 x 4096 x 2048: 1.77 ms against 1.78 with the
// dequantisation of the decode kernels; staging the activations with 4-byte copies so that one 16-byte read is a whole A operand was
// slower, 1.85). RTX 4050, best tile per size, against the compiled W4A16 op: 0.82-1.19x (mostly 0.9-1.0x); Marlin 0.55-0.88x.
constexpr int PF_WM = 2;
constexpr int PF_PF = 4;      // B prefetch distance, in k16 steps

template <uint32_t MASK> __device__ __forceinline__ uint32_t lop_or(uint32_t w) {     // (w & MASK) | 0x64006400
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(w), "n"(MASK), "n"(0x64006400));
    return r;
}
__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}
template <int MT, int WN, int PS>
__global__ void __launch_bounds__(PF_WM * WN * 32)
bir_gemm_pf(const __half *__restrict__ A, const uint4 *__restrict__ Bp, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp,
            const __half *__restrict__ bias, __half *__restrict__ y, int rows, int K, int N) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int NW = PF_WM * WN, BM = PF_WM * MT * 16, STAGE_BYTES = BM * G * 2;
    static_assert(NW % 4 == 0, "the staging keeps row & 3 fixed per thread");
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, wm = w / WN, wn = w % WN;
    const int nblocks64 = N / 64, nb = blockIdx.x * WN + wn, row0 = blockIdx.y * BM;
    const int nchunks = K / G, nsteps = K / 16;
    const int brows = min(BM, rows - row0);

    float acc[MT][8][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    // as bir_gemm_mk: thread (w, lane) copies 8-byte piece `lane` of rows w, w + NW, ... (row & 3 == w & 3 for all of them)
    const int st_off = mk_off(w, 4 * (lane / 16) + lane % 4, (lane / 4) % 4);
    const __half *st_src = A + static_cast<size_t>(row0 + w) * K + 4 * lane;
    auto stage_A = [&](int chunk, int buf) {
        uint8_t *dst = smem + buf * STAGE_BYTES + w * (G * 2) + st_off;
        const __half *src = st_src + chunk * G;
#pragma unroll
        for (int r = 0; r < BM / NW; ++r) {
            const bool ok = w + NW * r < brows;
            cp_async8(dst + r * NW * (G * 2), ok ? src + static_cast<size_t>(NW * r) * K : A, ok);
        }
    };
#pragma unroll
    for (int st = 0; st < PS - 1; ++st) {
        if (st < nchunks) stage_A(st, st);
        cp_commit();
    }

    const size_t bstride = static_cast<size_t>(nblocks64) * 32;
    const uint4 *bptr = Bp + static_cast<size_t>(nb) * 32 + lane;
    uint4 bring[PF_PF];
#pragma unroll
    for (int p = 0; p < PF_PF; ++p) bring[p] = (p < nsteps) ? __ldg(bptr + p * bstride) : make_uint4(0, 0, 0, 0);
    const size_t sidx = static_cast<size_t>(nb) * 8 + lane / 4;
    const int g = lane / 4, tq = lane % 4;
    const int abase = (wm * MT * 16 + g) * (G * 2);

    for (int c = 0; c < nchunks; ++c) {
        cp_wait<PS - 2>();
        __syncthreads();
        {
            const int nxt = c + PS - 1;
            if (nxt < nchunks) stage_A(nxt, nxt % PS);
            cp_commit();
        }
        uint32_t s2[8], zl[8], zh[8];      // per n8 tile: scale, -(1024 + z), -(64 + z) (both halves)
        {
            const uint4 sc = __ldg(Sp + sidx + static_cast<size_t>(c) * nblocks64 * 8);
            const uint2 zr = __ldg(Zp + sidx + static_cast<size_t>(c) * nblocks64 * 8);
            const uint32_t sw[4] = {sc.x, sc.y, sc.z, sc.w};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t half_bits = (sw[j / 2] >> ((j & 1) * 16)) & 0xFFFFu;
                s2[j] = half_bits | (half_bits << 16);
            }
            const uint32_t zw[2] = {zr.x, zr.y};
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t z = (zw[j / 4] >> ((j % 4) * 8)) & 0xFFu;
                const uint32_t hl = 0xE400u | z, hh = 0xD400u | (z << 4);   // -(1024 + z), -(64 + z): exact f16 bit patterns
                zl[j] = hl | (hl << 16);
                zh[j] = hh | (hh << 16);
            }
        }
        const uint8_t *abuf = smem + (c % PS) * STAGE_BYTES + abase;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int t = c * 8 + ks;
            const uint4 b = bring[ks % PF_PF];
            if (t + PF_PF < nsteps) bring[ks % PF_PF] = __ldg(bptr + static_cast<size_t>(t + PF_PF) * bstride);
            const uint32_t wq[4] = {b.x, b.y, b.z, b.w};
            uint32_t bf[8][2];
            constexpr uint32_t SIXTEENTH = 0x2C002C00u;                     // 1/16 in both halves
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t w8 = wq[q] >> 8;
                // nibble sh of each half: sh = 0 -> [2q][0], 4 -> [2q][1], 8 -> [2q+1][0], 12 -> [2q+1][1]; (1024 + 16 q) / 16 - (64 + z) = q - z
                bf[2 * q][0] = hmul2u(hadd2u(lop_or<0x000F000Fu>(wq[q]), zl[2 * q]), s2[2 * q]);
                bf[2 * q][1] = hmul2u(hfma2u(lop_or<0x00F000F0u>(wq[q]), SIXTEENTH, zh[2 * q]), s2[2 * q]);
                bf[2 * q + 1][0] = hmul2u(hadd2u(lop_or<0x000F000Fu>(w8), zl[2 * q + 1]), s2[2 * q + 1]);
                bf[2 * q + 1][1] = hmul2u(hfma2u(lop_or<0x00F000F0u>(w8), SIXTEENTH, zh[2 * q + 1]), s2[2 * q + 1]);
            }
            const int aoff = mk_off(g, ks, tq);                    // rows g + 16 mt and g + 8 + 16 mt have the same row & 3
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint2 lo = *reinterpret_cast<const uint2 *>(abuf + mt * 16 * (G * 2) + aoff);
                const uint2 hi = *reinterpret_cast<const uint2 *>(abuf + (mt * 16 + 8) * (G * 2) + aoff);
                const uint32_t a[4] = {lo.x, hi.x, lo.y, hi.y};
#pragma unroll
                for (int jj = 0; jj < 8; ++jj) mma16816(acc[mt][jj], a, bf[jj][0], bf[jj][1]);
            }
        }
    }
    cp_wait<0>();

    const int arow = wm * MT * 16 + g;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int row = row0 + arow + mt * 16;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int col = nb * 64 + jj * 8 + tq * 2;
            float b0 = 0.f, b1 = 0.f;
            if (bias != nullptr) { b0 = __half2float(bias[col]); b1 = __half2float(bias[col + 1]); }
            if (row < rows)
                *reinterpret_cast<__half2 *>(y + static_cast<size_t>(row) * N + col) = __floats2half2_rn(acc[mt][jj][0] + b0, acc[mt][jj][1] + b1);
            if (row + 8 < rows)
                *reinterpret_cast<__half2 *>(y + static_cast<size_t>(row + 8) * N + col) = __floats2half2_rn(acc[mt][jj][2] + b0, acc[mt][jj][3] + b1);
        }
    }
}

template <int MT, int WN, int PS>
void launch_pf(const __half *xa, const uint4 *bp, const uint4 *sp, const uint2 *zp, const __half *bb, __half *yy, int m, int k, int n,
               int dev, cudaStream_t stream) {
    constexpr int BM = PF_WM * MT * 16;
    const size_t sm = static_cast<size_t>(PS) * BM * G * 2;
    static std::atomic<bool> raised[64];
    if (sm > 48 * 1024 && (dev >= 64 || !raised[dev].load())) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(bir_gemm_pf<MT, WN, PS>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)));
        if (dev < 64) raised[dev].store(true);
    }
    const dim3 grid(static_cast<unsigned>(n / (64 * WN)), static_cast<unsigned>((m + BM - 1) / BM));
    bir_gemm_pf<MT, WN, PS><<<grid, PF_WM * WN * 32, sm, stream>>>(xa, bp, sp, zp, bb, yy, m, k, n);
}

// repack: one thread per (k16 row, 64-column strip, lane) of B, and per (group, strip, lane / 4) of scales and zeros
__global__ void bir_repack(const uint8_t *__restrict__ packed, const __half *__restrict__ scale, const uint8_t *__restrict__ zero,
                           uint4 *__restrict__ Bp, uint4 *__restrict__ Sp, uint2 *__restrict__ Zp, int K, int N, int variant) {
    const int nb64 = N / 64;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t nB = static_cast<size_t>(K / 16) * nb64 * 32, nS = static_cast<size_t>(K / G) * nb64 * 8;
    auto q = [&](int k, int col) -> uint32_t { return (packed[static_cast<size_t>(k) * (N / 2) + col / 2] >> (4 * (col & 1))) & 0xFu; };
    if (i < nB) {
        const int lane = i % 32;
        const size_t t0 = i / 32;
        const int nb = t0 % nb64, kk = static_cast<int>(t0 / nb64);
        const int g = lane / 4, tq = lane % 4, k0 = kk * 16 + 2 * tq;
        // the four K rows of this thread's fragments: mma k = 2c, 2c+1, 2c+8, 2c+9 (variant 1: the permuted order of bir_gemm_ar)
        const int kp = (kk / 4) * 64 + 16 * tq + 4 * (kk % 4);
        const int r0 = variant ? kp : k0, r1 = variant ? kp + 1 : k0 + 1, r8 = variant ? kp + 2 : k0 + 8, r9 = variant ? kp + 3 : k0 + 9;
        uint32_t w[4];
        for (int t = 0; t < 4; ++t) {
            uint32_t word = 0;
            for (int u = 0; u < 2; ++u) {
                int col = nb * 64 + (2 * t + u) * 8 + g;
                word |= q(r0, col) << (4 * (2 * u + 0)) | q(r8, col) << (4 * (2 * u + 1)) | q(r1, col) << (4 * (2 * u + 4)) |
                        q(r9, col) << (4 * (2 * u + 5));
            }
            w[t] = word;
        }
        Bp[i] = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if (i < nS) {
        const int g8 = i % 8;
        const size_t t0 = i / 8;
        const int nb = t0 % nb64, g = static_cast<int>(t0 / nb64);
        uint32_t sw[4], zw[2] = {0, 0};
        for (int jj = 0; jj < 4; ++jj) {
            uint32_t lo = __half_as_ushort(scale[static_cast<size_t>(g) * N + nb * 64 + (2 * jj) * 8 + g8]);
            uint32_t hi = __half_as_ushort(scale[static_cast<size_t>(g) * N + nb * 64 + (2 * jj + 1) * 8 + g8]);
            sw[jj] = lo | hi << 16;
        }
        for (int j = 0; j < 8; ++j) zw[j / 4] |= static_cast<uint32_t>(zero[static_cast<size_t>(g) * N + nb * 64 + j * 8 + g8] & 0xFF) << (8 * (j % 4));
        Sp[i] = make_uint4(sw[0], sw[1], sw[2], sw[3]);
        Zp[i] = make_uint2(zw[0], zw[1]);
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
    at::Tensor out = at::empty({nB * 16 + nS * 16 + nS * 8}, packed.options().dtype(at::kByte));
    uint8_t *base = out.data_ptr<uint8_t>();
    const int threads = 256;
    const int64_t blocks = (std::max(nB, nS) + threads - 1) / threads;
    bir_repack<<<static_cast<unsigned>(blocks), threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint8_t *>(packed.data_ptr<int8_t>()), reinterpret_cast<const __half *>(scale.data_ptr<at::Half>()),
        reinterpret_cast<const uint8_t *>(zero.data_ptr<int8_t>()), reinterpret_cast<uint4 *>(base), reinterpret_cast<uint4 *>(base + nB * 16),
        reinterpret_cast<uint2 *>(base + nB * 16 + nS * 16), static_cast<int>(K), static_cast<int>(N), static_cast<int>(variant));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Any number of rows through bir_gemm_pf (variant 4 of bir_decode, the S argument is `cfg`: 0 = by row count, 1 / 2 = a fixed tile).
at::Tensor bir_prefill(const at::Tensor &x, const at::Tensor &weights, int64_t K, int64_t N, int64_t cfg, const c10::optional<at::Tensor> &bias) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() == 2 && x.size(1) == K && x.size(0) >= 1,
                "bir_decode variant 4: x must be a contiguous f16 [M, K] CUDA tensor");
    TORCH_CHECK(K % G == 0 && N % 128 == 0 && cfg >= 0 && cfg <= 2 && (cfg != 2 || N % 256 == 0), "bir_decode variant 4: K % 128 and N % 128 (tile 2: 256) must be 0, cfg 0..2");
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
    if (cfg == 2 || (cfg == 0 && M >= 2048 && N % 256 == 0)) launch_pf<4, 4, 3>(xa, bp, sp, zp, bb, yy, m, k, n, dev, st);
    else launch_pf<2, 2, 3>(xa, bp, sp, zp, bb, yy, m, k, n, dev, st);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

// x [M <= 16, K] f16 @ the repacked weights of `bir_repack_cuda` (any shape, may be padded at the end), K split in S slices (K / 128 % S == 0): f16 [M, N], + bias [N] f16 when given.
at::Tensor bir_decode_cuda(const at::Tensor &x, const at::Tensor &weights, int64_t K, int64_t N, int64_t S, const c10::optional<at::Tensor> &bias,
                           int64_t variant) {
    // variant 3: bir_gemm_mk with these S slices; variant 2 with more than 8 rows: bir_gemm_mk with its own split (mk_splits). RTX 4050, 16 rows,
    // 4 layer shapes: bir_gemm_mk 0.98-1.04x Marlin, bir_gemm_sw<true> (the 9..16-row path before) 0.96-1.02x; in vLLM the latter lost 6 % at 16 requests
    const bool mk = variant == 3 || (variant == 2 && x.dim() == 2 && x.size(0) > 8);
    if (variant == 4) return bir_prefill(x, weights, K, N, S, bias);
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() == 2 && x.size(1) == K && x.size(0) >= 1 &&
                x.size(0) <= (mk ? MK_ROWS : ROWS), "bir_decode: x must be a contiguous f16 [1..16, K] CUDA tensor (variants 2, 3: [1..64, K])");
    if (mk && variant == 2) S = mk_choose(x.device().index(), K, N, x.size(0));
    TORCH_CHECK(K % G == 0 && N % (64 * WARPS) == 0 && S >= 1 && (K / G) % S == 0, "bir_decode: bad K / N / S");
    const int64_t nb64 = N / 64, nB = (K / 16) * nb64 * 32, nS = (K / G) * nb64 * 8;
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.numel() >= nB * 16 + nS * 24, "bir_decode: weights are not those of bir_repack for this K, N");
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
    const uint4 *bp = reinterpret_cast<const uint4 *>(base), *sp = reinterpret_cast<const uint4 *>(base + nB * 16);
    const uint2 *zp = reinterpret_cast<const uint2 *>(base + nB * 16 + nS * 16);
    float *pp = S > 1 ? part.data_ptr<float>() : nullptr;
    const __half *bb = bias.has_value() ? reinterpret_cast<const __half *>(b.data_ptr<at::Half>()) : nullptr;
    __half *yy = reinterpret_cast<__half *>(y.data_ptr<at::Half>());
    const int m = static_cast<int>(M), k = static_cast<int>(K), n = static_cast<int>(N), kl = static_cast<int>(K / S);
    if (mk) {
        const dim3 g2(static_cast<unsigned>(N / 64), static_cast<unsigned>(S));
        const int mt = (m + 15) / 16;
        const size_t sm = static_cast<size_t>(STAGES) * mt * 16 * G * 2;   // >= the (MK_WK - 1) * 4 KiB of the final reduction
        if (mt == 1) bir_gemm_mk<1><<<g2, MK_WK * 32, sm, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        else if (mt == 2) bir_gemm_mk<2><<<g2, MK_WK * 32, sm, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        else if (mt == 3) bir_gemm_mk<3><<<g2, MK_WK * 32, sm, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        else {
            // 48 KiB of activations plus the static shared memory of split_reduce: past the default limit, once per device
            static std::atomic<bool> raised[64];
            const int dev = x.device().index();
            if (dev >= 64 || !raised[dev].load()) {
                C10_CUDA_CHECK(cudaFuncSetAttribute(bir_gemm_mk<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(sm)));
                if (dev < 64) raised[dev].store(true);
            }
            bir_gemm_mk<4><<<g2, MK_WK * 32, sm, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
        }
    } else if (variant == 0)
        bir_gemm<<<grid, WARPS * 32, smem, stream>>>(xa, bp, sp, zp, pp, cnt, bb, yy, m, k, n, kl);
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
