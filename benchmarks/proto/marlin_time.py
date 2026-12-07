"""Marlin (vLLM's gptq_marlin_gemm, uint4b8, group 128) alone, cold weights, for comparing with the CUDA prototypes of this directory.

    python benchmarks/proto/marlin_time.py K N rows [rows ...]
prints one line per row count: best and median of 27 timings (CUDA events) after a 256 MB READ that evicts L2. (Until 2026-12-07 it wrote the
256 MB: the dirty lines left in L2 were written back during the timed call, which made Marlin read 1.4x slower on the RTX 4050.)
"""
import sys

import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
from vllm.scalar_type import scalar_types


def main():
    K, N, *rows = (int(a) for a in sys.argv[1:])
    w = torch.randn(K, N, device="cuda", dtype=torch.float16) / 4
    _, q, s, g_idx, sort_idx, _ = marlin_quantize(w, scalar_types.uint4b8, 128, False)
    ws = marlin_make_workspace_new(w.device)
    flush = torch.zeros(64 << 20, device="cuda", dtype=torch.float32)
    for M in rows:
        act = torch.rand(M, K, device="cuda", dtype=torch.float16)

        def f():
            return ops.marlin_gemm(act, None, q, None, s, None, None, None, g_idx, sort_idx, ws, scalar_types.uint4b8, M, N, K,
                                   is_k_full=True, use_atomic_add=False, use_fp32_reduce=True)

        for _ in range(20):
            f()
        ts = []
        for _ in range(30):
            flush.max()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            f()
            b.record()
            b.synchronize()
            ts.append(a.elapsed_time(b) * 1000)
        ts = sorted(ts[3:])
        print(f"Marlin M={M} K={K} N={N}: best {ts[0]:.1f} us, median {ts[len(ts) // 2]:.1f}")


if __name__ == "__main__":
    main()
