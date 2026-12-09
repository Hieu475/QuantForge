#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <vector>
#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        cudaError_t e = (x);                                                                                                               \
        if (e) {                                                                                                                           \
            printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e));                                                               \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)
static int S, L, W;
__constant__ float xs[1024];

// 0: raw streaming read of the 4-bit words (bandwidth ceiling), cheap sum
__global__ void k_read(const uint32_t *p, long *out, int S, int words) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S)
        return;
    uint32_t a = 0;
    for (int j = 0; j < words; ++j)
        a += __ldg(p + (size_t)j * S + s);
    out[s] = a;
}
// 1: 4-bit packed, unpack + fma with x
__global__ void k_pack4(const uint32_t *p, float *out, int S, int words) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S)
        return;
    float acc = 0;
    int i = 0;
    for (int j = 0; j < words; ++j) {
        uint32_t w = __ldg(p + (size_t)j * S + s);
#pragma unroll
        for (int k = 0; k < 8; ++k, ++i)
            acc = fmaf((float)(int)((w >> (4 * k)) & 15) - 8.f, xs[i & 1023], acc);
    }
    out[s] = acc;
}
// 2: Huffman, one symbol per lookup (8-bit peek). lut in shared
__global__ void k_huff1(const uint32_t *p, const uint16_t *lut_g, float *out, int S, int L, int W) {
    __shared__ uint16_t lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        lut[i] = lut_g[i];
    __syncthreads();
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S)
        return;
    uint64_t buf = 0;
    int nb = 0;
    int j = 0;
    float acc = 0;
    for (int i = 0; i < L; ++i) {
        if (nb < 16) {
            buf |= (uint64_t)__ldg(p + (size_t)j * S + s) << nb;
            ++j;
            nb += 32;
        }
        uint32_t e = lut[buf & 255];
        int len = e >> 4;
        buf >>= len;
        nb -= len;
        acc = fmaf((float)(int)(e & 15) - 8.f, xs[i & 1023], acc);
    }
    out[s] = acc;
}
// 3: Huffman, up to two symbols per lookup (11-bit peek)
__global__ void k_huff2(const uint32_t *p, const uint16_t *lut_g, float *out, int S, int L, int W) {
    __shared__ uint16_t lut[2048];
    for (int i = threadIdx.x; i < 2048; i += blockDim.x)
        lut[i] = lut_g[i];
    __syncthreads();
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= S)
        return;
    uint64_t buf = 0;
    int nb = 0;
    int j = 0;
    float acc = 0;
    int i = 0;
    while (i < L) {
        if (nb < 22) {
            buf |= (uint64_t)__ldg(p + (size_t)j * S + s) << nb;
            ++j;
            nb += 32;
        }
        uint32_t e = lut[buf & 2047];
        int len = (e >> 8) & 15;
        buf >>= len;
        nb -= len;
        acc = fmaf((float)(int)(e & 15) - 8.f, xs[i & 1023], acc);
        ++i;
        if ((e >> 12) == 2) {
            acc = fmaf((float)(int)((e >> 4) & 15) - 8.f, xs[i & 1023], acc);
            ++i;
        }
    }
    out[s] = acc;
}
int main() {
    FILE *f = fopen("data.bin", "rb");
    int h[3];
    fread(h, 4, 3, f);
    S = h[0];
    L = h[1];
    W = h[2];
    std::vector<uint16_t> l1(256), l2(2048);
    fread(l1.data(), 2, 256, f);
    fread(l2.data(), 2, 2048, f);
    std::vector<uint32_t> hw((size_t)W * S), pw((size_t)(L / 8) * S);
    fread(hw.data(), 4, hw.size(), f);
    fread(pw.data(), 4, pw.size(), f);
    double avg;
    fread(&avg, 8, 1, f);
    std::vector<float> x(1024);
    for (int i = 0; i < 1024; ++i)
        x[i] = ((i * 37) % 17 - 8) / 8.f;
    CK(cudaMemcpyToSymbol(xs, x.data(), 4096));
    const int NB = 12; // rotate buffers so the L2 (24 MB) never holds the data
    uint32_t *dh[NB], *dp[NB];
    uint16_t *d1, *d2;
    float *out;
    long *outl;
    for (int b = 0; b < NB; ++b) {
        CK(cudaMalloc(&dh[b], hw.size() * 4));
        CK(cudaMemcpy(dh[b], hw.data(), hw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&dp[b], pw.size() * 4));
        CK(cudaMemcpy(dp[b], pw.data(), pw.size() * 4, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d1, 512));
    CK(cudaMemcpy(d1, l1.data(), 512, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d2, 4096));
    CK(cudaMemcpy(d2, l2.data(), 4096, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&out, S * 4));
    CK(cudaMalloc(&outl, S * 8));
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    double bytes4 = (double)(L / 8) * S * 4, bytesH = (double)W * S * 4, bytesHideal = (double)S * L * avg / 8;
    printf("weights %d, 4-bit %.2f MB, huffman %.2f MB (padded), %.2f MB (no padding)\n", S * L, bytes4 / 1e6, bytesH / 1e6,
           bytesHideal / 1e6);
    for (int tpb : {128, 256}) {
        int grid = (S + tpb - 1) / tpb;
        auto run = [&](int mode, const char *name, double bytes) {
            std::vector<float> ts;
            for (int it = 0; it < 60; ++it) {
                int bi = it % NB;
                cudaEventRecord(a);
                if (mode == 0)
                    k_read<<<grid, tpb>>>(dp[bi], outl, S, L / 8);
                if (mode == 1)
                    k_pack4<<<grid, tpb>>>(dp[bi], out, S, L / 8);
                if (mode == 2)
                    k_huff1<<<grid, tpb>>>(dh[bi], d1, out, S, L, W);
                if (mode == 3)
                    k_huff2<<<grid, tpb>>>(dh[bi], d2, out, S, L, W);
                cudaEventRecord(b);
                CK(cudaEventSynchronize(b));
                float ms;
                cudaEventElapsedTime(&ms, a, b);
                if (it >= 10)
                    ts.push_back(ms * 1000);
            }
            std::sort(ts.begin(), ts.end());
            float med = ts[ts.size() / 2];
            printf("tpb %3d  %-28s %6.1f us  %6.1f GB/s of its own bytes\n", tpb, name, med, bytes / med / 1e3);
            return med;
        };
        run(0, "read 4-bit words only", bytes4);
        run(1, "4-bit unpack + fma", bytes4);
        run(2, "huffman 1 symbol / lookup", bytesH);
        run(3, "huffman <=2 symbols / lookup", bytesH);
    }
    // correctness of the decoders against the reference sums
    return 0;
}
