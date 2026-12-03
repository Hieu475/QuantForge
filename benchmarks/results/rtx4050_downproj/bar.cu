// Does __syncthreads() wait for the thread's outstanding global loads? One block; every iteration loads the data of the NEXT iteration (16 B per
// thread, a fresh cache line, L2 never warm), does ALU work on the data of the current one, optionally synchronises, and works again.
// If the barrier does not wait: time per iteration ~ max(work, latency / distance). If it does: ~ latency + work.
#include <cstdio>
#include <vector>
#include <algorithm>
#define CHECK(x) do { cudaError_t e = (x); if (e) { printf("cuda error %s at line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)
template <int BAR, int work>
__global__ void k(const int4 *__restrict__ data, long n_iter, float *out) {
  __shared__ volatile int sink[128];
  int t = threadIdx.x;
  float a = 1.0f + t, b = 0.5f, c = 0.25f, d = 2.0f;
  int4 cur = data[t * 4];                       // a stride of 64 B per thread: 128 threads touch 8 KiB per iteration
  for (long it = 1; it <= n_iter; ++it) {
    int4 next = data[(it * 128 + t) * 4];       // prefetch for the next iteration
#pragma unroll
    for (int w = 0; w < work; ++w) {            // 4 independent chains: ALU work that does not touch memory
      a = fmaf(a, 0.9999f, (float)cur.x); b = fmaf(b, 0.9999f, (float)cur.y); c = fmaf(c, 0.9999f, (float)cur.z); d = fmaf(d, 0.9999f, (float)cur.w);
    }
    if (BAR) __syncthreads();
#pragma unroll
    for (int w = 0; w < work; ++w) { a = fmaf(a, 0.9998f, b); b = fmaf(b, 0.9998f, c); c = fmaf(c, 0.9998f, d); d = fmaf(d, 0.9998f, 1.0f); }
    if (BAR) __syncthreads();
    cur = next;
  }
  sink[t] = 1;
  out[t] = a + b + c + d + cur.x;
}

template <int W> int run(const int4 *data, long iters, float *out, char *flush, size_t fb) {
  cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); double res[2];
  for (int bar = 0; bar < 2; ++bar) {
    std::vector<float> ts;
    for (int r = 0; r < 9; ++r) {
      CHECK(cudaMemset(flush, r, fb)); CHECK(cudaMemset(flush, r + 1, fb));
      cudaEventRecord(e0);
      if (bar) k<1, W><<<1, 128>>>(data, iters, out); else k<0, W><<<1, 128>>>(data, iters, out);
      cudaEventRecord(e1); CHECK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end()); res[bar] = ts[4] * 1e6 / iters;
  }
  printf("  %4d                    |  %8.1f | %8.1f\n", W, res[0], res[1]); return 0;
}
int main() {
  const long iters = 4000, bytes = (iters + 2) * 128 * 4 * sizeof(int4);
  int4 *data; float *out; CHECK(cudaMalloc(&data, bytes)); CHECK(cudaMalloc(&out, 128 * sizeof(float))); CHECK(cudaMemset(data, 1, bytes));
  char *flush; const size_t fb = 256u << 20; CHECK(cudaMalloc(&flush, fb));
  printf("work(FMA rounds per half) | ns per iteration: no barrier | with __syncthreads\n");
  run<4>(data, iters, out, flush, fb); run<8>(data, iters, out, flush, fb); run<16>(data, iters, out, flush, fb);
  run<32>(data, iters, out, flush, fb); run<48>(data, iters, out, flush, fb); run<64>(data, iters, out, flush, fb);
  return 0;
}
