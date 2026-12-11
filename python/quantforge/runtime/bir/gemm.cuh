// Part of bir_decode.cu, included inside its anonymous namespace: the register-B GEMM kernel, for any number of rows.
#pragma once

// ------------------------------------------------------------------------------------------------------------------------------------------
// y [rows, N] = x [rows, K] @ W (INT4 or INT3 weights, group size 128) on the weights of bir_repack.
//
// A block takes MT * 16 (<= 64) rows x NC column strips of 64 and has NC x WK warps: the WK warps of a strip split its K steps (warp wk takes the k16 steps
// wk, wk + WK, ... of every 128-deep chunk), and all warps share one staging of the activations. A thread keeps 16 B (3-bit: 12 B) of repacked
// weights per k16 step in registers, MK_PF steps ahead, and dequantises them straight into the mma operands. The activations of a chunk
// ([MT * 16, 128] f16) go through shared memory in 16-byte cp.async pieces, the segments XOR-swizzled by row, and a thread loads a whole A
// fragment with one ldmatrix. The WK partial sums of a strip are added in shared memory at the end.
//
// gridDim.x = column blocks (N / (64 NC)), gridDim.y = K slices (each writes f32 partials; the last block of a column block adds them; the
// slices differ by at most one 128-deep chunk), gridDim.z = row blocks of MT * 16 rows (the caller picks MT: planned per layer shape and row count, see bir_plan).
//
// Against Marlin per layer shape (RTX 4050, Llama-3.2-3B and Qwen2.5-3B shapes): see research/PLAN_PHASE_B_D.md. Two things that cost time to
// find: the scales and zeros must stay packed two per register (the kernel is register-bound, and operand selectors take either half for free),
// and the activations must be copied through L1 (every column block on an SM reads the same ones).
constexpr int BIR_WK = 2;        // warps per 64-column strip, splitting K
constexpr int BIR_NC = 2;        // 64-column strips per block
constexpr int BIR_ROWS = 64;     // rows of a block
constexpr int BIR_PF = 2;        // weight prefetch distance, in a warp's k16 steps

template <int MT, int BITS>
__global__ void __launch_bounds__(BIR_WK * BIR_NC * 32)
bir_gemm(const __half *__restrict__ A, const uint4 *__restrict__ Bp, const uint4 *__restrict__ Sp, const uint2 *__restrict__ Zp,
         float *__restrict__ part, unsigned *__restrict__ cnt, const __half *__restrict__ bias, __half *__restrict__ y, int rows, int K,
         int N) {
    extern __shared__ __align__(16) uint8_t smem[];
    constexpr int WK = BIR_WK, NC = BIR_NC, WARPS = WK * NC, NT = WARPS * 32, M = MT * 16, SPW = 8 / WK, STAGE_BYTES = M * G * 2, NJ = 8;
    constexpr int RR = NT / 16;                      // rows a round of 16-byte copies covers
    static_assert(8 % WK == 0 && SPW % BIR_PF == 0, "WK must divide 8 and BIR_PF the steps of a warp per chunk");
    static_assert(M % RR == 0, "whole copy rounds");
    static_assert(BITS == 3 || BITS == 4, "BITS");
    // the row block: its own activations, output rows, partials and arrival counters
    const int row0 = blockIdx.z * M;
    A += static_cast<size_t>(row0) * K;
    y += static_cast<size_t>(row0) * N;
    if (gridDim.y > 1) {
        part += static_cast<size_t>(blockIdx.z) * gridDim.y * M * N;
        cnt += static_cast<size_t>(blockIdx.z) * gridDim.x;
    }
    rows = rows - row0 < M ? rows - row0 : M;

    const int w = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int strip = w / WK, wk = w % WK;
    const int nblocks64 = N / 64, nb = blockIdx.x * NC + strip;
    const int chunks = K / G, base = chunks / gridDim.y, extra = chunks % gridDim.y, slice = blockIdx.y;
    const int k_begin = (slice * base + (slice < extra ? slice : extra)) * G, nchunks = base + (slice < extra ? 1 : 0);

    float acc[MT][NJ][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    // activations: thread t copies segment t % 16 (8 values) of rows t / 16 + RR r; a row past `rows` is zero-filled
    const int st_row = threadIdx.x / 16, st_seg = threadIdx.x % 16;
    auto stage_A = [&](int chunk, int buf) {
        const __half *src = A + k_begin + chunk * G + st_seg * 8 + static_cast<size_t>(st_row) * K;
        uint8_t *dst = smem + buf * STAGE_BYTES + st_row * (G * 2);
#pragma unroll
        for (int r = 0; r < M / RR; ++r) {
            const int row = st_row + r * RR;
            cp_async16_ca(dst + ((st_seg ^ (row & 7)) << 4), src, row < rows);
            src += static_cast<size_t>(RR) * K;
            dst += RR * (G * 2);
        }
    };
#pragma unroll
    for (int st = 0; st < STAGES - 1; ++st) {
        if (st < nchunks) stage_A(st, st);
        cp_commit();
    }

    const int nsteps = nchunks * SPW;                              // this warp's steps: chunk c, j = 0 .. SPW - 1 -> k16 step 8 c + j WK + wk
    const size_t bstride = static_cast<size_t>(nblocks64) * 32;
    auto bptr = b_base<BITS>(Bp, static_cast<size_t>(k_begin / 16) + wk, bstride, nb, lane);
    // step t of this warp is k16 step t * WK past the first one (SPW * WK = 8, a whole chunk): one pointer that advances
    StepWords<BITS> bring[BIR_PF];
#pragma unroll
    for (int p = 0; p < BIR_PF; ++p) {
        bring[p] = (p < nsteps) ? load_step<BITS>(bptr, bstride, 0) : StepWords<BITS>{{0, 0, 0, 0}};
        bptr = b_advance<BITS>(bptr, bstride, WK);
    }
    // the shared memory offsets of this thread's A fragments, one per step of a chunk
    int aoff[SPW];
#pragma unroll
    for (int j = 0; j < SPW; ++j) aoff[j] = (lane & 15) * (G * 2) + ((((2 * (j * WK + wk)) + (lane >> 4)) ^ (lane & 7)) << 4);

    const size_t sidx = static_cast<size_t>(k_begin / G) * nblocks64 * 8 + static_cast<size_t>(nb) * 8 + lane / 4;
    const size_t sstep = static_cast<size_t>(nblocks64) * 8;
    const uint4 *sptr = Sp + sidx;
    const uint2 *zptr = Zp + sidx;
    uint4 sc_next = __ldg(sptr);
    uint2 zr_next = __ldg(zptr);
    const int g = lane / 4, tq = lane % 4;
    // the exponent bits of the dequantised values, in a register for the whole loop (the compiler would otherwise spend an instruction per value)
    uint32_t ex;
    asm volatile("mov.b32 %0, 0x64006400;" : "=r"(ex));

    for (int c = 0; c < nchunks; ++c) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        {
            const int nxt = c + STAGES - 1;
            if (nxt < nchunks) stage_A(nxt, nxt % STAGES);
            cp_commit();
        }
        // scales and zeros of the 8 column tiles of this 128-deep group
        const uint4 sc = sc_next;
        const uint2 zr = zr_next;
        sptr += sstep;
        zptr += sstep;
        if (c + 1 < nchunks) {
            sc_next = __ldg(sptr);
            zr_next = __ldg(zptr);
        }
        const uint32_t sw[4] = {sc.x, sc.y, sc.z, sc.w};
        // 4-bit: two tiles per register (see dq4_step); 3-bit: one register per tile
        uint32_t zp2[4], nz2[4], zt[NJ], s2[NJ];
        if constexpr (BITS == 4) {
            zp2[0] = __byte_perm(zr.x, 0x64u, 0x4140);
            zp2[1] = __byte_perm(zr.x, 0x64u, 0x4342);
            zp2[2] = __byte_perm(zr.y, 0x64u, 0x4140);
            zp2[3] = __byte_perm(zr.y, 0x64u, 0x4342);
#pragma unroll
            for (int q = 0; q < 4; ++q) nz2[q] = ((zp2[q] & 0x00FF00FFu) << 4) | 0xD400D400u;
        } else {
            const uint32_t zw[2] = {zr.x, zr.y};
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const uint32_t half_bits = (sw[j / 2] >> ((j & 1) * 16)) & 0xFFFFu;
                s2[j] = half_bits | (half_bits << 16);
                const uint32_t h = 0x6400u | ((zw[j / 4] >> ((j % 4) * 8)) & 0xFFu);
                zt[j] = h | (h << 16);
            }
        }
        // ldmatrix and mma are volatile asm and keep their order, so all A fragments of the chunk are loaded before the first mma.
        // Lane l gives row l & 7 of matrix l >> 3 (matrices: rows 0..7 / 8..15 of a tile x k 0..7 / 8..15 of the step).
        const uint8_t *abuf = smem + (c % STAGES) * STAGE_BYTES;
        uint32_t a[SPW][MT][4];
#pragma unroll
        for (int j = 0; j < SPW; ++j) {
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) ldsm4(a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], abuf + mt * 16 * (G * 2) + aoff[j]);
        }
#pragma unroll
        for (int j = 0; j < SPW; ++j) {
            const int t = c * SPW + j;
            const StepWords<BITS> b = bring[j % BIR_PF];
            if (t + BIR_PF < nsteps) bring[j % BIR_PF] = load_step<BITS>(bptr, bstride, 0);
            bptr = b_advance<BITS>(bptr, bstride, WK);
            uint32_t bf[NJ][2];
            if constexpr (BITS == 4)
                dq4_step(b.w, zp2, nz2, sw, ex, bf);
            else
                dq_step<3>(b.w, zt, s2, bf);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int jj = 0; jj < NJ; ++jj) mma16816(acc[mt][jj], a[j][mt], bf[jj][0], bf[jj][1]);
        }
    }
    cp_wait<0>();
    __syncthreads();

    // the WK partial sums of a tile are added in shared memory by the warps with wk == 0, which write y (one slice) or the partials (S
    // slices); all tiles at once: one pair of barriers (buffer [NC * MT][WK - 1][NJ * 4 values][32 lanes] f32, <= the staged activations)
    float *red = reinterpret_cast<float *>(smem);
    float *out = gridDim.y == 1 ? nullptr : part + static_cast<size_t>(blockIdx.y) * M * N;
    if (wk > 0) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            float *dst = red + (static_cast<size_t>(strip * MT + mt) * (WK - 1) + wk - 1) * (NJ * 128) + lane;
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
            for (int r = 0; r < WK - 1; ++r) {
                const float *src = red + (static_cast<size_t>(strip * MT + mt) * (WK - 1) + r) * (NJ * 128) + lane;
#pragma unroll
                for (int jj = 0; jj < NJ; ++jj)
#pragma unroll
                    for (int e = 0; e < 4; ++e) acc[mt][jj][e] += src[(jj * 4 + e) * 32];
            }
            const int row = mt * 16 + g;
#pragma unroll
            for (int jj = 0; jj < NJ; ++jj) {
                const int col = nb * 64 + jj * 8 + tq * 2;
                if (out == nullptr) {
                    float b0 = 0.f, b1 = 0.f;
                    if (bias != nullptr) {
                        b0 = __half2float(bias[col]);
                        b1 = __half2float(bias[col + 1]);
                    }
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
    if (out != nullptr) split_reduce<64 * NC, M, NT>(part, cnt, bias, y, rows, N);
}
