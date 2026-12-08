// Part of bir_decode.cu, included inside its anonymous namespace: the decode kernels for 1..16 rows (bir_gemm and its register-A / swapped variants).
#pragma once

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

