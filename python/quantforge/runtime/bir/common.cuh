// Part of bir_decode.cu, included inside its anonymous namespace: constants, PTX wrappers, dequantisation and the split-K epilogue shared by the kernels.
#pragma once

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

// 3-bit weights (layout of bir_repack variant 2): the 32 values of a thread's fragments for one k16 step are 16 pairs P = 2 * tile + r (r = 0: k pair
// (2c, 2c + 1), r = 1: (2c + 8, 2c + 9)) of a low and a high value, in three words: w0 / w1 hold the low 2 bits of the pairs 0..7 / 8..15 (the low value of pair P
// at bit 2 P, the high value 16 bits above), w2 the high bit (low value of pair P at bit P, high value at 16 + P). A pair is selected by `P` (compile time).
template <int P>
__device__ __forceinline__ uint32_t dq3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t zt, uint32_t s2) {
    const uint32_t lo = ((P < 8 ? w0 : w1) >> (2 * (P % 8))) & 0x00030003u;
    const uint32_t hi = (P >= 2 ? (w2 >> (P - 2)) : (w2 << (2 - P))) & 0x00040004u;
    return hmul2u(hsub2u(lo | hi | 0x64006400u, zt), s2);
}

// the 16 operand registers of one k16 step, bf[tile][r], from the words of a thread (4-bit: w[0..3]; 3-bit: w[0..2])
template <int BITS>
__device__ __forceinline__ void dq_step(const uint32_t (&w)[4], const uint32_t (&zt)[8], const uint32_t (&s2)[8], uint32_t (&bf)[8][2]) {
    if constexpr (BITS == 4) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            bf[2 * q][0] = dq(w[q], 0, zt[2 * q], s2[2 * q]);
            bf[2 * q][1] = dq(w[q], 4, zt[2 * q], s2[2 * q]);
            bf[2 * q + 1][0] = dq(w[q], 8, zt[2 * q + 1], s2[2 * q + 1]);
            bf[2 * q + 1][1] = dq(w[q], 12, zt[2 * q + 1], s2[2 * q + 1]);
        }
    } else {
#define QF_DQ3(P) bf[(P) / 2][(P) % 2] = dq3<P>(w[0], w[1], w[2], zt[(P) / 2], s2[(P) / 2]);
        QF_DQ3(0) QF_DQ3(1) QF_DQ3(2) QF_DQ3(3) QF_DQ3(4) QF_DQ3(5) QF_DQ3(6) QF_DQ3(7)
        QF_DQ3(8) QF_DQ3(9) QF_DQ3(10) QF_DQ3(11) QF_DQ3(12) QF_DQ3(13) QF_DQ3(14) QF_DQ3(15)
#undef QF_DQ3
    }
}

// the words of the k16 step `kstep` of a thread: 4-bit: one 16-byte load from the uint4 array Bp; 3-bit: three 4-byte loads, word i of step s at
// [(s * 3 + i) * nblocks64 * 32 + strip * 32 + lane] (every warp load is a 128-byte line)
template <int BITS>
__device__ __forceinline__ const uint4 *b_base(const uint4 *__restrict__ Bp, size_t k16, size_t bstride, size_t nb, int lane) {
    if constexpr (BITS == 4)
        return Bp + k16 * bstride + nb * 32 + lane;
    else
        return reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(Bp) + k16 * 3 * bstride + nb * 32 + lane);
}

template <int BITS>
struct StepWords {
    uint32_t w[4];
};
template <int BITS>
__device__ __forceinline__ StepWords<BITS> load_step(const uint4 *__restrict__ base, size_t bstride, size_t kstep) {
    StepWords<BITS> r;
    if constexpr (BITS == 4) {
        const uint4 v = __ldg(base + kstep * bstride);
        r.w[0] = v.x; r.w[1] = v.y; r.w[2] = v.z; r.w[3] = v.w;
    } else {
        const uint32_t *p = reinterpret_cast<const uint32_t *>(base) + kstep * 3 * bstride;
        r.w[0] = __ldg(p);
        r.w[1] = __ldg(p + bstride);
        r.w[2] = __ldg(p + 2 * bstride);
        r.w[3] = 0;
    }
    return r;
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

