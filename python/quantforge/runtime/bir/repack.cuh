// Part of bir_decode.cu, included inside its anonymous namespace: the weight repacking kernel (bir_repack).
#pragma once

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
        const int r0 = variant ? kp : k0, r1 = variant ? kp + 1 : k0 + 1, r8 = variant ? kp + 2 : k0 + 8, r9 = variant ? kp + 3 : k0 + 9;   // variants 1, 2: permuted
        if (variant == 2) {
            // 3-bit (dq3 in common.cuh): pair P = 2 tile + r, r = 0: (r0, r1), r = 1: (r8, r9); the values are 0..7
            uint32_t pw0 = 0, pw1 = 0, pw2 = 0;
            for (int P = 0; P < 16; ++P) {
                const int col = nb * 64 + (P / 2) * 8 + g;
                const uint32_t lo = q(P % 2 ? r8 : r0, col) & 7u, hi = q(P % 2 ? r9 : r1, col) & 7u;
                uint32_t &pw = P < 8 ? pw0 : pw1;
                pw |= (lo & 3u) << (2 * (P % 8)) | (hi & 3u) << (16 + 2 * (P % 8));
                pw2 |= (lo >> 2) << P | (hi >> 2) << (16 + P);
            }
            uint32_t *B3 = reinterpret_cast<uint32_t *>(Bp);
            const size_t base = (static_cast<size_t>(kk) * 3) * nb64 * 32 + static_cast<size_t>(nb) * 32 + lane;
            B3[base] = pw0;
            B3[base + static_cast<size_t>(nb64) * 32] = pw1;
            B3[base + 2 * static_cast<size_t>(nb64) * 32] = pw2;
        } else {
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


// 3-bit weights of bir_repack variant 2 -> f16 W [K, N] (what the prefill GEMM of a 3-bit layer multiplies by): one thread per (k16 step, strip, lane),
// the values and the arithmetic of dq3 (so that the result is the weight every decode kernel uses)
__global__ void bir_dequant3(const uint32_t *__restrict__ B3, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp, __half *__restrict__ W, int K, int N) {
    const int nb64 = N / 64;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(K / 16) * nb64 * 32) return;
    const int lane = i % 32;
    const size_t t0 = i / 32;
    const int nb = t0 % nb64, kk = static_cast<int>(t0 / nb64);
    const int g = lane / 4, tq = lane % 4;
    const int kp = (kk / 4) * 64 + 16 * tq + 4 * (kk % 4);
    const size_t base = (static_cast<size_t>(kk) * 3) * nb64 * 32 + static_cast<size_t>(nb) * 32 + lane;
    const uint32_t w0 = B3[base], w1 = B3[base + static_cast<size_t>(nb64) * 32], w2 = B3[base + 2 * static_cast<size_t>(nb64) * 32];
    const size_t sidx = static_cast<size_t>(kk / 8) * nb64 * 8 + static_cast<size_t>(nb) * 8 + g;
    const uint4 sc = Sp[sidx];
    const uint2 zr = Zp[sidx];
    const uint32_t sw[4] = {sc.x, sc.y, sc.z, sc.w}, zw[2] = {zr.x, zr.y};
    uint32_t bf[8][2], zt[8], s2[8];
    for (int j = 0; j < 8; ++j) {
        const uint32_t hb = (sw[j / 2] >> ((j & 1) * 16)) & 0xFFFFu;
        s2[j] = hb | (hb << 16);
        const uint32_t h = 0x6400u | ((zw[j / 4] >> ((j % 4) * 8)) & 0xFFu);
        zt[j] = h | (h << 16);
    }
    const uint32_t wv[4] = {w0, w1, w2, 0};
    dq_step<3>(wv, zt, s2, bf);
    for (int P = 0; P < 16; ++P) {
        const int col = nb * 64 + (P / 2) * 8 + g, krow = kp + (P % 2) * 2;       // pair r = 0: rows kp, kp + 1; r = 1: kp + 2, kp + 3
        const __half2 v = *reinterpret_cast<const __half2 *>(&bf[P / 2][P % 2]);
        W[static_cast<size_t>(krow) * N + col] = __low2half(v);
        W[static_cast<size_t>(krow + 1) * N + col] = __high2half(v);
    }
}
