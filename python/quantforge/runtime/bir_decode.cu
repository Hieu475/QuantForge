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
#include <cstdint>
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
    const int S = gridDim.y, c0 = blockIdx.x * 64 * WARPS;
    // four columns per thread (float4), the S loads of a group of four slices issued together: the latency of this tail is on the critical path
    for (int i = threadIdx.x; i < rows * (64 * WARPS / 4); i += WARPS * 32) {
        const int m = i / (64 * WARPS / 4), col = c0 + (i % (64 * WARPS / 4)) * 4;
        const float *src = part + static_cast<size_t>(m) * N + col;
        const size_t sstride = static_cast<size_t>(ROWS) * N;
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
    split_reduce(part, cnt, bias, y, rows, N);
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
    split_reduce(part, cnt, bias, y, rows, N);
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

// Arrival counters of the split-K epilogue, one per column strip, per device: zero when allocated and put back to zero by every call. One
// buffer per device is enough because the calls that use it are ordered on one stream (two streams running decode GEMMs at the same
// time would need one each).
unsigned *counters(int device, int64_t n) {
    static std::mutex mu;
    static std::vector<at::Tensor> bufs;
    std::lock_guard<std::mutex> lock(mu);
    if (static_cast<int>(bufs.size()) <= device) bufs.resize(device + 1);
    at::Tensor &t = bufs[device];
    // fixed size, never reallocated (a CUDA graph keeps the address it captured): 65536 strips of 128 columns
    TORCH_CHECK(n <= 65536, "bir_decode: N too large for the split-K counters");
    if (!t.defined())
        t = at::zeros({65536}, at::TensorOptions().device(at::kCUDA, device).dtype(at::kInt));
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

// x [M <= 16, K] f16 @ the repacked weights of `bir_repack_cuda` (any shape, may be padded at the end), K split in S slices (K / 128 % S == 0): f16 [M, N], + bias [N] f16 when given.
at::Tensor bir_decode_cuda(const at::Tensor &x, const at::Tensor &weights, int64_t K, int64_t N, int64_t S, const c10::optional<at::Tensor> &bias,
                           int64_t variant) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.is_contiguous() && x.dim() == 2 && x.size(1) == K && x.size(0) >= 1 && x.size(0) <= ROWS,
                "bir_decode: x must be a contiguous f16 [1..16, K] CUDA tensor");
    TORCH_CHECK(K % G == 0 && N % (64 * WARPS) == 0 && S >= 1 && (K / G) % S == 0, "bir_decode: bad K / N / S");
    const int64_t nb64 = N / 64, nB = (K / 16) * nb64 * 32, nS = (K / G) * nb64 * 8;
    TORCH_CHECK(weights.is_cuda() && weights.is_contiguous() && weights.numel() >= nB * 16 + nS * 24, "bir_decode: weights are not those of bir_repack for this K, N");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(x.data_ptr()) & 15) == 0 && (reinterpret_cast<uintptr_t>(weights.data_ptr()) & 15) == 0, "bir_decode: unaligned");
    const at::Tensor b = bias.has_value() ? bias->contiguous() : at::Tensor();
    TORCH_CHECK(!bias.has_value() || (b.scalar_type() == at::kHalf && b.numel() == N), "bir_decode: bias must be f16 [N]");
    c10::cuda::CUDAGuard guard(x.device());
    const int64_t M = x.size(0);
    at::Tensor y = at::empty({M, N}, x.options());
    at::Tensor part = S > 1 ? at::empty({S, ROWS, N}, x.options().dtype(at::kFloat)) : at::Tensor();
    unsigned *cnt = S > 1 ? counters(x.device().index(), N / (64 * WARPS)) : nullptr;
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
    if (variant == 0)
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
