"""K split of the register-B GEMM kernel (runtime/bir/gemm.cuh) per layer shape and row bucket.

The best split moves with the GPU and the shape more than a rule can follow, so it is measured once per (GPU, K, N) on the layer's own repacked weights,
at the upper row count of every bucket, cached in the autotune cache, and handed to the C++ op (``quantforge::bir_plan``), which uses it for every call of
that shape; a shape without a plan takes the rule of ``split_rule`` (bir_decode.cu). ``QUANTFORGE_NO_BIR_PLAN=1`` skips the planning.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

ROWS = (8, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512)      # the row buckets of the C++ op; past the last one the row blocks fill the GPU (S = 1)
_KEY_VERSION = 2
MAX_SLICES = 16
PART_MAX_BYTES = 1 << 26                                    # f32 partials of one split call


def candidates(K: int, N: int, rows: int, sms: int) -> list[int]:
    """Slice counts worth timing: every count that keeps two 128-deep chunks per slice, at most 16 blocks per SM."""
    chunks, zb = K // 128, (rows + 63) // 64
    blocks = (N // 128) * zb
    out = [1]
    for s in range(2, min(MAX_SLICES, chunks // 2) + 1):
        if blocks * s <= 16 * sms and s * zb * 64 * N * 4 <= PART_MAX_BYTES:
            out.append(s)
    return out


def _key(K: int, N: int, device: int, bits: int) -> str:
    gpu = torch.cuda.get_device_name(device).replace(" ", "_")
    return f"birgemm{_KEY_VERSION}|{gpu}|K{K}|N{N}" + ("|b3" if bits == 3 else "")


def plan(K: int, N: int, weights: torch.Tensor, measure: bool = True) -> Optional[list[int]]:
    """The K split of every row bucket for a K x N layer whose repacked weights (``bir.for_op``) are ``weights``, handed to the op. Cached;
    ``measure=False`` only looks it up. None when nothing is known (the op then uses its rule)."""
    if os.environ.get("QUANTFORGE_NO_BIR_PLAN") or not hasattr(torch.ops.quantforge, "bir_plan"):
        return None
    from . import autotune as at
    from .tile_plan import _time_two_passes

    device = weights.device.index if weights.device.index is not None else torch.cuda.current_device()
    bits = 3 if weights.dtype == torch.int8 else 4
    key = _key(K, N, device, bits)
    cache = at._load()
    if key in cache:
        splits = [int(v) for v in cache[key].split(",")]
    elif not measure:
        return None
    else:
        ops = torch.ops.quantforge
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        g = torch.Generator(device=weights.device).manual_seed(0)
        splits, drifted = [], False
        for rows in ROWS:
            cand = candidates(K, N, rows, sms)
            if len(cand) == 1:
                splits.append(1)
                continue
            x = (torch.rand(rows, K, device=weights.device, generator=g) * 2 - 1).half()
            runs = [(lambda S=S, x=x: ops.bir_decode(x, weights, K, N, S, None)) for S in cand]
            for f in runs:
                f()                                    # first launch of each instantiation out of the timing
            times = _time_two_passes(runs, hot=(x,))
            drifted |= bool(getattr(times, "drifted", False))
            best = min(range(len(cand)), key=lambda i: times[i])
            splits.append(cand[best])
            if os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
                print(f"bir plan K={K} N={N} rows={rows}: " + "  ".join(f"S{s} {t * 1e6:.1f}" for s, t in zip(cand, times)), flush=True)
        at._remember(cache, key, ",".join(map(str, splits)), sure=not drifted)
    torch.ops.quantforge.bir_plan(device + (1000 if bits == 3 else 0), K, N, splits)       # 3-bit layers: filed under device + 1000
    return splits
