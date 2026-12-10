// Part of bir_decode.cu, included inside its anonymous namespace: the kernel for any number of rows (bir_gemm_pf).
#pragma once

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
__device__ __forceinline__ void cp_async16(uint32_t s, const void *g) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(g));
}

template <uint32_t MASK> __device__ __forceinline__ uint32_t lop_or(uint32_t w) {     // (w & MASK) | 0x64006400
    uint32_t r;
    asm("lop3.b32 %0, %1, %2, %3, 0xea;" : "=r"(r) : "r"(w), "n"(MASK), "n"(0x64006400));
    return r;
}
__device__ __forceinline__ uint32_t hfma2u(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r; asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r;
}
// The last of the S blocks of a tile (one per K slice) sums the fp32 partials part[S][rows][N] of its rows [row0, row0 + brows) and writes y (+ bias).
template <int COLS, int NT>
__device__ __noinline__ void pf_split_reduce(const float *__restrict__ part, unsigned *__restrict__ cnt, const __half *__restrict__ bias, __half *__restrict__ y,
                                             int row0, int brows, int rows, int N) {
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    const int tile = blockIdx.x + blockIdx.y * gridDim.x, S = gridDim.z;
    if (threadIdx.x == 0) {
        const unsigned old = atomicAdd(cnt + tile, 1u);
        last = (old == static_cast<unsigned>(S - 1));
        if (last) cnt[tile] = 0;                            // ready for the next call (the S - 1 others have already counted)
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int c0 = blockIdx.x * COLS;
    const size_t sstride = static_cast<size_t>(rows) * N;
    for (int i = threadIdx.x; i < brows * (COLS / 4); i += NT) {
        const int m = row0 + i / (COLS / 4), col = c0 + (i % (COLS / 4)) * 4;
        const float *src = part + static_cast<size_t>(m) * N + col;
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
            const float4 p = __ldcg(reinterpret_cast<const float4 *>(src + sl * sstride));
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

// SPLIT: gridDim.z blocks per tile, each over an equal share of the 128-groups of K (fp32 partials in `part`, the last one adds them): narrow layers have
// too few column x row tiles to fill the GPU at small row counts.
// SB: the weights of a chunk are staged in shared memory with cp.async next to the activations and read from there (Marlin's data path), instead of each warp
// loading them into registers PF_PF steps ahead: the two row warps share one read of them. It costs 8 * WN * 512 bytes per stage.
template <int MT, int WN, int PS, int MB = 1, bool SPLIT = false, int WM = PF_WM, bool SB = false>
__global__ void __launch_bounds__(WM * WN * 32, MB)
bir_gemm_pf(const __half *__restrict__ A, const uint4 *__restrict__ Bp, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp,
            const __half *__restrict__ bias, __half *__restrict__ y, int rows, int K, int N, float *__restrict__ part, unsigned *__restrict__ cnt) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int NW = WM * WN, BM = WM * MT * 16, A_BYTES = BM * G * 2, B_BYTES = SB ? 8 * WN * 512 : 0, STAGE_BYTES = A_BYTES + B_BYTES;
    static_assert(NW % 4 == 0, "the staging keeps row & 3 fixed per thread");
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32, wm = w / WN, wn = w % WN;
    const int nblocks64 = N / 64, nb = blockIdx.x * WN + wn, row0 = blockIdx.y * BM;
    // SPLIT: block z takes the 128-groups [z * ng / S, (z + 1) * ng / S) (S need not divide ng)
    const int ng = K / G, c_begin = SPLIT ? static_cast<int>(blockIdx.z * ng / gridDim.z) : 0;
    const int nchunks = SPLIT ? static_cast<int>((blockIdx.z + 1) * ng / gridDim.z) - c_begin : ng, nsteps = nchunks * 8;
    const int brows = min(BM, rows - row0);

    float acc[MT][8][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    // as bir_gemm_mk: thread (w, lane) copies 8-byte piece `lane` of rows w, w + NW, ... (row & 3 == w & 3 for all of them); one pointer step
    // per row, rows past `brows` are skipped (stale smem rows only feed output rows that are not written)
    const int st_off = mk_off(w, 4 * (lane / 16) + lane % 4, (lane / 4) % 4);
    const int st_valid = brows > w ? (brows - w + NW - 1) / NW : 0;
    const __half *st_src = A + static_cast<size_t>(row0 + w) * K + static_cast<size_t>(c_begin) * G + 4 * lane;
    const uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const size_t st_step = static_cast<size_t>(NW) * K;
    auto stage_A = [&](int chunk, int buf) {
        const uint32_t dst = smem_u32 + buf * STAGE_BYTES + w * (G * 2) + st_off;
        const __half *src = st_src + chunk * G;
#pragma unroll
        for (int r = 0; r < BM / NW; ++r) {
            cp_async8_if(dst + r * NW * (G * 2), src, r < st_valid);
            src += st_step;
        }
        if constexpr (SB) {                    // the 8 k16 steps x WN strips x 32 lanes of 16 bytes of this chunk
            const size_t bs = static_cast<size_t>(nblocks64) * 32;
            const uint4 *bsrc = Bp + static_cast<size_t>(c_begin + chunk) * 8 * bs + static_cast<size_t>(blockIdx.x * WN) * 32;
#pragma unroll
            for (int r = 0; r < 8 / WM; ++r) {
                const int piece = static_cast<int>(threadIdx.x) + r * NW * 32;
                cp_async16(smem_u32 + buf * STAGE_BYTES + A_BYTES + piece * 16, bsrc + static_cast<size_t>(piece / (WN * 32)) * bs + piece % (WN * 32));
            }
        }
    };
#pragma unroll
    for (int st = 0; st < PS - 1; ++st) {
        if (st < nchunks) stage_A(st, st);
        cp_commit();
    }

    const size_t bstride = static_cast<size_t>(nblocks64) * 32;
    const uint4 *bptr = Bp + static_cast<size_t>(c_begin) * 8 * bstride + static_cast<size_t>(nb) * 32 + lane;
    uint4 bring[PF_PF];
#pragma unroll
    for (int p = 0; p < PF_PF; ++p) bring[p] = (!SB && p < nsteps) ? __ldg(bptr + p * bstride) : make_uint4(0, 0, 0, 0);
    const size_t sidx = static_cast<size_t>(c_begin) * nblocks64 * 8 + static_cast<size_t>(nb) * 8 + lane / 4;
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
            uint4 b;
            if constexpr (SB) {
                b = *reinterpret_cast<const uint4 *>(smem + (c % PS) * STAGE_BYTES + A_BYTES + ks * WN * 512 + wn * 512 + lane * 16);
            } else {
                b = bring[ks % PF_PF];
                if (t + PF_PF < nsteps) bring[ks % PF_PF] = __ldg(bptr + static_cast<size_t>(t + PF_PF) * bstride);
            }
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
    float *out = SPLIT ? part + static_cast<size_t>(blockIdx.z) * rows * N : nullptr;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        const int row = row0 + arow + mt * 16;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int col = nb * 64 + jj * 8 + tq * 2;
            if constexpr (SPLIT) {
                if (row < rows) *reinterpret_cast<float2 *>(out + static_cast<size_t>(row) * N + col) = make_float2(acc[mt][jj][0], acc[mt][jj][1]);
                if (row + 8 < rows) *reinterpret_cast<float2 *>(out + static_cast<size_t>(row + 8) * N + col) = make_float2(acc[mt][jj][2], acc[mt][jj][3]);
            } else {
                float b0 = 0.f, b1 = 0.f;
                if (bias != nullptr) { b0 = __half2float(bias[col]); b1 = __half2float(bias[col + 1]); }
                if (row < rows)
                    *reinterpret_cast<__half2 *>(y + static_cast<size_t>(row) * N + col) = __floats2half2_rn(acc[mt][jj][0] + b0, acc[mt][jj][1] + b1);
                if (row + 8 < rows)
                    *reinterpret_cast<__half2 *>(y + static_cast<size_t>(row + 8) * N + col) = __floats2half2_rn(acc[mt][jj][2] + b0, acc[mt][jj][3] + b1);
            }
        }
    }
    if constexpr (SPLIT) pf_split_reduce<64 * WN, WM * WN * 32>(part, cnt, bias, y, row0, brows, rows, N);
}
