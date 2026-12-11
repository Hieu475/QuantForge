// Part of bir_decode.cu, included inside its anonymous namespace: constants, PTX wrappers, dequantisation and the split-K epilogue of the kernel.
#pragma once

constexpr int G = 128;     // quantisation group = the K chunk of one pipeline step
constexpr int STAGES = 3;  // cp.async depth of the activations

// 16-byte copy through L1: the activations of a block are read again by the blocks of the other column strips on its SM. A 0-byte source (a row
// past the last one) zero-fills the destination.
__device__ __forceinline__ void cp_async16_ca(void *smem, const void *gmem, bool valid) {
    uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    int size = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem), "r"(size));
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
// the low / high half of x in both halves; the compiler turns these into operand selectors of the f16 instruction that reads them
__device__ __forceinline__ uint32_t dup_lo(uint32_t x) {
    uint32_t r;
    asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n mov.b32 %0, {lo, lo};\n}" : "=r"(r) : "r"(x));
    return r;
}
__device__ __forceinline__ uint32_t dup_hi(uint32_t x) {
    uint32_t r;
    asm("{\n .reg .b16 lo, hi;\n mov.b32 {lo, hi}, %1;\n mov.b32 %0, {hi, hi};\n}" : "=r"(r) : "r"(x));
    return r;
}

// 4-bit: the 16 operand registers of one k16 step, bf[tile][r] = (q - z) * s, from the four words of a thread (word q: tiles 2q in its bytes
// 0 / 2 and 2q + 1 in its bytes 1 / 3). Scales and zeros of two tiles share a register (low half: tile 2q): sp2 f16 scales, zp2 = 0x6400 | z
// (1024 + z), nz2 = 0xD400 | z << 4 (-(64 + z)). The low nibbles are 1024 + q after OR-ing `ex` (0x64006400); the high ones 1024 + 16 q, and
// (1024 + 16 q) / 16 - (64 + z) = q - z comes out of one fused multiply-add, exactly. One shift per word instead of three.
__device__ __forceinline__ void dq4_step(const uint32_t (&w)[4], const uint32_t (&zp2)[4], const uint32_t (&nz2)[4], const uint32_t (&sp2)[4],
                                         uint32_t ex, uint32_t (&bf)[8][2]) {
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t x = h == 0 ? w[q] : w[q] >> 8;
            const uint32_t z = h == 0 ? dup_lo(zp2[q]) : dup_hi(zp2[q]), nz = h == 0 ? dup_lo(nz2[q]) : dup_hi(nz2[q]);
            const uint32_t s = h == 0 ? dup_lo(sp2[q]) : dup_hi(sp2[q]);
            uint32_t even, odd, t;
            asm("lop3.b32 %0, %1, 0x000F000F, %2, 0xEA;" : "=r"(even) : "r"(x), "r"(ex));
            asm("lop3.b32 %0, %1, 0x00F000F0, %2, 0xEA;" : "=r"(odd) : "r"(x), "r"(ex));
            asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(t) : "r"(odd), "r"(0x2C002C00u), "r"(nz));
            bf[2 * q + h][0] = hmul2u(hsub2u(even, z), s);
            bf[2 * q + h][1] = hmul2u(t, s);
        }
    }
}

// 3-bit weights (bir_repack with bits = 3): the 32 values of a thread's fragments for one k16 step are 16 pairs P = 2 * tile + r (r = 0: k pair
// (2c, 2c + 1), r = 1: (2c + 8, 2c + 9)) of a low and a high value, in three words: w0 / w1 hold the low 2 bits of the pairs 0..7 / 8..15 (the low value of pair P
// at bit 2 P, the high value 16 bits above), w2 the high bit (low value of pair P at bit P, high value at 16 + P). A pair is selected by `P` (compile time).
template <int P>
__device__ __forceinline__ uint32_t dq3(uint32_t w0, uint32_t w1, uint32_t w2, uint32_t zt, uint32_t s2) {
    const uint32_t lo = ((P < 8 ? w0 : w1) >> (2 * (P % 8))) & 0x00030003u;
    const uint32_t hi = (P >= 2 ? (w2 >> (P - 2)) : (w2 << (2 - P))) & 0x00040004u;
    return hmul2u(hsub2u(lo | hi | 0x64006400u, zt), s2);
}

// 3-bit: the 16 operand registers of one k16 step from the three words of a thread; zt = 1024 + z and the scales s2, one register per tile
template <int BITS>
__device__ __forceinline__ void dq_step(const uint32_t (&w)[4], const uint32_t (&zt)[8], const uint32_t (&s2)[8], uint32_t (&bf)[8][2]) {
    static_assert(BITS == 3, "4-bit weights: dq4_step");
#define QF_DQ3(P) bf[(P) / 2][(P) % 2] = dq3<P>(w[0], w[1], w[2], zt[(P) / 2], s2[(P) / 2]);
        QF_DQ3(0) QF_DQ3(1) QF_DQ3(2) QF_DQ3(3) QF_DQ3(4) QF_DQ3(5) QF_DQ3(6) QF_DQ3(7)
        QF_DQ3(8) QF_DQ3(9) QF_DQ3(10) QF_DQ3(11) QF_DQ3(12) QF_DQ3(13) QF_DQ3(14) QF_DQ3(15)
#undef QF_DQ3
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

// `p` (from b_base) moved `k16` k16 steps on
template <int BITS>
__device__ __forceinline__ const uint4 *b_advance(const uint4 *p, size_t bstride, size_t k16) {
    if constexpr (BITS == 4)
        return p + k16 * bstride;
    else
        return reinterpret_cast<const uint4 *>(reinterpret_cast<const uint32_t *>(p) + k16 * 3 * bstride);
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
// inlined: inlined, it changes how the compiler schedules the main loop of the kernels (small batches, 1536x17920 warm: 27.4 us instead of 23.5).
// COLS columns per block, PROWS rows per slice of `part`, NT threads.
template <int COLS, int PROWS, int NT>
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
