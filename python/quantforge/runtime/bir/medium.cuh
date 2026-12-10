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

__device__ __forceinline__ void cp_async8_if(uint32_t s, const void *gmem, bool valid) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %2, 0;\n @p cp.async.ca.shared.global [%0], [%1], 8;\n}\n" ::"r"(s), "l"(gmem), "r"(static_cast<int>(valid)));
}

// byte offset in a staged row (256 bytes) of slot tq of k16 step ks
__device__ __forceinline__ int mk_off(int row, int ks, int tq) { return (((2 * ks + (tq >> 1)) ^ ((row & 3) << 1)) << 4) + ((tq & 1) << 3); }

// NH = 2: a block of 2 MK_WK warps, the second half of the warps taking the upper 32 columns of the strip: the accumulators of a warp are
// halved (64 rows: 64 registers instead of 128), so twice as many warps fit on an SM; the staged activations are shared as before.
template <int MT, int MK_WK = 4, int MK_PF = 2, int NH = 1, int BITS = 4>
__global__ void __launch_bounds__(MK_WK * NH * 32)
bir_gemm_mk(const __half *__restrict__ A, const uint4 *__restrict__ Bp, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp,
            float *__restrict__ part, unsigned *__restrict__ cnt, const __half *__restrict__ bias, __half *__restrict__ y, int rows, int K,
            int N, int klen) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int WARPS = MK_WK * NH, M = MT * 16, NT = WARPS * 32, SPW = 8 / MK_WK, STAGE_BYTES = M * G * 2, NJ = 8 / NH;
    static_assert(8 % MK_WK == 0 && SPW % MK_PF == 0, "MK_WK must divide 8 and MK_PF the steps of a warp per chunk");
    static_assert(NH == 1 || NH == 2, "NH column halves");
    static_assert(BITS == 3 || BITS == 4, "BITS");
    static_assert(BITS == 4 || NH == 1, "3-bit weights: one column group per warp");
    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nh = w % NH, wk = w / NH;
    const int nblocks64 = N / 64, nb = blockIdx.x;
    const int k_begin = blockIdx.y * klen, nchunks = klen / G;

    float acc[MT][NJ][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    // 32 pieces of 8 bytes per row: warp w copies piece `lane` of rows w, w + WARPS, ...
    static_assert(16 % WARPS == 0, "one piece per thread and row group of WARPS");
    const int st_ks = 4 * (lane / 16) + lane % 4, st_tq = (lane / 4) % 4;
    // staged row w + WARPS r: its offset depends on (row & 3) only, which alternates between two values when WARPS == 2, else is one
    const int st_off_even = mk_off(w, st_ks, st_tq), st_off_odd = mk_off(w + WARPS, st_ks, st_tq);
    // rows past `rows` are not copied (their smem is stale): an mma row only feeds its own output row, which is not written
    const int st_valid = rows > w ? (rows - w + WARPS - 1) / WARPS : 0;
    const __half *st_src = A + k_begin + 4 * lane + static_cast<size_t>(w) * K;
    const uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const size_t st_step = static_cast<size_t>(WARPS) * K;
    // address work of the copy loop is a pointer step per row (it was a clamped 64-bit address per row and chunk: 40 % of the loop)
    auto stage_A = [&](int chunk, int buf) {
        const uint32_t dst = smem_u32 + buf * STAGE_BYTES + w * (G * 2);
        const __half *src = st_src + chunk * G;
#pragma unroll
        for (int r = 0; r < M / WARPS; ++r) {
            cp_async8_if(dst + r * WARPS * (G * 2) + ((r & 1) ? st_off_odd : st_off_even), src, r < st_valid);
            src += st_step;
        }
    };
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < nchunks) stage_A(st, st);
        cp_commit();
    }

    const int nsteps = nchunks * SPW;                              // this warp's steps: chunk c, j = 0 .. SPW - 1 -> k16 step 8 c + j MK_WK + wk
    const size_t bstride = static_cast<size_t>(nblocks64) * 32;
    const uint4 *bptr = b_base<BITS>(Bp, static_cast<size_t>(k_begin / 16) + wk, bstride, nb, lane);
    auto kstep_of = [&](int t) { return static_cast<size_t>((t / SPW) * 8 + (t % SPW) * MK_WK); };
    // the 16 bytes of a thread hold the fragments of the 8 n8 tiles (two words per pair of tiles); half h takes the words 2h, 2h + 1
    auto ldb = [&](int t) -> StepWords<BITS> {
        if constexpr (NH == 1) {
            return load_step<BITS>(bptr, bstride, kstep_of(t));
        } else {
            const uint2 v = __ldg(reinterpret_cast<const uint2 *>(bptr + kstep_of(t) * bstride) + nh);
            StepWords<BITS> r;
            r.w[0] = v.x; r.w[1] = v.y; r.w[2] = 0; r.w[3] = 0;
            return r;
        }
    };
    StepWords<BITS> bring[MK_PF];
#pragma unroll
    for (int p = 0; p < MK_PF; ++p) bring[p] = (p < nsteps) ? ldb(p) : StepWords<BITS>{{0, 0, 0, 0}};

    const size_t sidx = static_cast<size_t>(k_begin / G) * nblocks64 * 8 + static_cast<size_t>(nb) * 8 + lane / 4;
    auto lds = [&](size_t i) -> uint4 {
        if constexpr (NH == 1) {
            return __ldg(Sp + i);
        } else {
            const uint2 v = __ldg(reinterpret_cast<const uint2 *>(Sp + i) + nh);
            return make_uint4(v.x, v.y, 0, 0);
        }
    };
    auto ldz = [&](size_t i) -> uint2 {
        if constexpr (NH == 1) {
            return __ldg(Zp + i);
        } else {
            return make_uint2(__ldg(reinterpret_cast<const unsigned *>(Zp + i) + nh), 0u);
        }
    };
    uint4 sc_next = lds(sidx);
    uint2 zr_next = ldz(sidx);
    const int g = lane / 4, tq = lane % 4;

    for (int c = 0; c < nchunks; ++c) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nxt = c + STAGES - 1;
            if (nxt < nchunks) stage_A(nxt, nxt % STAGES);
            cp_commit();
        }
        uint32_t s2[NJ], zt[NJ];
        {
            const uint32_t sw[4] = {sc_next.x, sc_next.y, sc_next.z, sc_next.w};
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const uint32_t half_bits = (sw[j / 2] >> ((j & 1) * 16)) & 0xFFFFu;
                s2[j] = half_bits | (half_bits << 16);
            }
            const uint32_t zw[2] = {zr_next.x, zr_next.y};
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const uint32_t h = 0x6400u | ((zw[j / 4] >> ((j % 4) * 8)) & 0xFFu);
                zt[j] = h | (h << 16);
            }
        }
        if (c + 1 < nchunks) {
            sc_next = lds(sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
            zr_next = ldz(sidx + static_cast<size_t>(c + 1) * nblocks64 * 8);
        }
        const uint8_t *abuf = smem + (c % STAGES) * STAGE_BYTES;
#pragma unroll
        for (int j = 0; j < SPW; ++j) {
            const int t = c * SPW + j, ks = j * MK_WK + wk;
            const StepWords<BITS> b = bring[j % MK_PF];
            if (t + MK_PF < nsteps) bring[j % MK_PF] = ldb(t + MK_PF);
            uint32_t bf[NJ][2];
            if constexpr (NH == 1) {
                dq_step<BITS>(b.w, zt, s2, bf);
            } else {
                const uint32_t wd[4] = {b.w[0], b.w[1], 0, 0};
#pragma unroll
                for (int q = 0; q < NJ / 2; ++q) {
                    bf[2 * q][0] = dq(wd[q], 0, zt[2 * q], s2[2 * q]);
                    bf[2 * q][1] = dq(wd[q], 4, zt[2 * q], s2[2 * q]);
                    bf[2 * q + 1][0] = dq(wd[q], 8, zt[2 * q + 1], s2[2 * q + 1]);
                    bf[2 * q + 1][1] = dq(wd[q], 12, zt[2 * q + 1], s2[2 * q + 1]);
                }
            }
            const int off = mk_off(g, ks, tq);                     // rows g + 16 mt and g + 8 + 16 mt have the same row & 3
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint2 lo = *reinterpret_cast<const uint2 *>(abuf + (mt * 16 + g) * (G * 2) + off);
                const uint2 hi = *reinterpret_cast<const uint2 *>(abuf + (mt * 16 + g + 8) * (G * 2) + off);
                const uint32_t a[4] = {lo.x, hi.x, lo.y, hi.y};
#pragma unroll
                for (int jj = 0; jj < NJ; ++jj) mma16816(acc[mt][jj], a, bf[jj][0], bf[jj][1]);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    // the MK_WK partial sums of a tile are added in shared memory by the warps with wk == 0, which write y (one slice) or the partials (S
    // slices); all MT row tiles at once: one pair of barriers (buffer [MT][MK_WK - 1][NH][NJ * 4 values][32 lanes] f32, <= the staged activations)
    float *red = reinterpret_cast<float *>(smem);
    float *out = gridDim.y == 1 ? nullptr : part + static_cast<size_t>(blockIdx.y) * MK_ROWS * N;
    if (wk > 0) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float *dst = red + ((static_cast<size_t>(mt) * (MK_WK - 1) + wk - 1) * NH + nh) * (NJ * 128) + lane;
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj)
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
                const float *src = red + ((static_cast<size_t>(mt) * (MK_WK - 1) + r) * NH + nh) * (NJ * 128) + lane;
#pragma unroll
                for (int jj = 0; jj < NJ; ++jj)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mt][jj][e] += src[(jj * 4 + e) * 32];
            }
            const int row = mt * 16 + g;
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj) {
                const int col = nb * 64 + (nh * NJ + jj) * 8 + tq * 2;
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
    if (out != nullptr) split_reduce<64, MK_ROWS, NT>(part, cnt, bias, y, rows, N);
}
