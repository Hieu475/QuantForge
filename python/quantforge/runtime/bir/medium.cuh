// Part of bir_decode.cu, included inside its anonymous namespace: the kernel for medium batches, up to 64 rows (bir_gemm_mk).
#pragma once

// ------------------------------------------------------------------------------------------------------------------------------------------
// Medium batches (17..64 rows; also usable from 1 row): the weights of bir_repack variant 1 (the layout the decode op keeps), one 64-column
// strip per block and the K steps of the block split over its MK_WK warps (warp wk takes the k16 steps wk, wk + MK_WK, ... of every 128-deep
// chunk): Marlin's in-block K split, which keeps MK_WK warps issuing on a strip where one warp per strip (bir_gemm) stalls on latency.
// The activations of a chunk ([MT * 16 rows, 128] f16) are staged once in shared memory (cp.async, 8-byte pieces) in the K order of the
// permuted weights: piece p (original k 4p .. 4p + 3) goes to k16 step 4 (p / 16) + p % 4, slot (p / 4) % 4, so the mma A fragment of a
// thread is one 8-byte read per 8 rows; the 16-byte segments are XOR-swizzled by row so that the reads of a half warp hit distinct banks.
// The MK_WK partial sums are added in shared memory at the end; K slices (gridDim.y) as in bir_gemm. Prototype: benchmarks/proto/bir_m64.cu
// (RTX 3090, 64 x 4096 x 4096: 48.1 us against Marlin's 49.2).
constexpr int MK_WK = 4;      // warps per block (default; the kernel is a template over 2, 4, 8)
constexpr int MK_PF = 2;      // B prefetch distance, in this warp's k16 steps (default)
constexpr int MK_ROWS = 64;   // rows of a slice of the split-K partials

__device__ __forceinline__ void cp_async8(void *smem, const void *gmem, bool valid) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    int size = valid ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
}

// byte offset in a staged row (256 bytes) of slot tq of k16 step ks
__device__ __forceinline__ int mk_off(int row, int ks, int tq) { return (((2 * ks + (tq >> 1)) ^ ((row & 3) << 1)) << 4) + ((tq & 1) << 3); }

template <int MT, int MK_WK = 4, int MK_PF = 2>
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
    static_assert(NT % 32 == 0 && 16 % MK_WK == 0, "one piece per thread and row group of MK_WK");
    const int st_ks = 4 * (lane / 16) + lane % 4, st_tq = (lane / 4) % 4;
    const __half *st_src = A + k_begin + 4 * lane + static_cast<size_t>(wk) * K;
    auto stage_A = [&](int chunk, int buf) {
        uint8_t *dst = smem + buf * STAGE_BYTES + wk * (G * 2);
        const __half *src = st_src + chunk * G;
#pragma unroll
        for (int r = 0; r < M / MK_WK; ++r) {
            const bool ok = wk + MK_WK * r < rows;
            cp_async8(dst + r * MK_WK * (G * 2) + mk_off(wk + MK_WK * r, st_ks, st_tq), ok ? src + static_cast<size_t>(MK_WK * r) * K : A, ok);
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
    // all MT row tiles at once: one pair of barriers instead of MT (the buffer is [MT][MK_WK - 1][32 values][32 lanes], <= the staged activations)
    float *red = reinterpret_cast<float *>(smem);
    float *out = gridDim.y == 1 ? nullptr : part + static_cast<size_t>(blockIdx.y) * MK_ROWS * N;
    if (wk > 0) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float *dst = red + (static_cast<size_t>(mt) * (MK_WK - 1) + wk - 1) * 32 * 32 + lane;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj)
#pragma unroll
                for (int e = 0; e < 4; ++e) dst[(jj * 4 + e) * 32] = acc[mt][jj][e];
        }
    }
    __syncthreads();
    if (wk == 0) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int r = 0; r < MK_WK - 1; ++r) {
                const float *src = red + (static_cast<size_t>(mt) * (MK_WK - 1) + r) * 32 * 32 + lane;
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
    }
    __syncthreads();
    if (out != nullptr) split_reduce<64, MK_ROWS, MK_WK * 32>(part, cnt, bias, y, rows, N);
}

