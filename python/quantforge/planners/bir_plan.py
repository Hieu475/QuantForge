"""K split of the medium-batch register-B kernel (``bir_gemm_mk``, 9..64 rows; runtime/bir_decode.cu) per layer shape and row bucket.

The best split moves with the GPU more than a rule can follow: 2-3 blocks per SM on an RTX 3090 (82 SMs; 3584 x 3584 at 64 rows: 4 slices
42.0 us, 14 slices 64.5), up to 13 on an RTX 4050 (20 SMs; 4096 x 4096 at 32 rows: 4 slices 59.4 us, 1 slice 68.6). So the split is measured
once per (GPU, K, N) on the layer's own repacked weights, for 16, 32, 48 and 64 rows, cached in the autotune cache, and handed to the C++ op
(``quantforge::bir_mk_plan``), which uses it for every call of that shape; a shape without a plan takes the rule of ``mk_splits``.
``QUANTFORGE_NO_BIR_PLAN=1`` skips the planning (the rule then decides).
"""
from __future__ import annotations

import os
from typing import Optional

import torch

ROWS = (16, 32, 48, 64)       # the row buckets of the C++ op: 1..16, 17..32, 33..48, 49..64
_KEY_VERSION = 1
MAX_SLICES = 16


def candidates(K: int, N: int, sms: int) -> list[int]:
    """Slice counts worth timing: divisors of K / 128 that keep two 128-deep chunks per slice, from one block per SM to 16 per SM."""
    chunks, strips = K // 128, N // 64
    out = [s for s in range(1, min(MAX_SLICES, chunks // 2) + 1) if chunks % s == 0 and strips * s <= 16 * sms]
    return out or [1]


def _key(K: int, N: int, device: int, bits: int = 4) -> str:
    gpu = torch.cuda.get_device_name(device).replace(" ", "_")
    return f"birmk{_KEY_VERSION}|{gpu}|K{K}|N{N}" + ("|b3" if bits == 3 else "")


def plan(K: int, N: int, weights: torch.Tensor, measure: bool = True) -> Optional[list[int]]:
    """The K split for 16 / 32 / 48 / 64 rows of a K x N layer whose repacked weights (``bir.for_op``, variant-1 layout) are ``weights``, and hand
    it to the op. Cached; ``measure=False`` only looks it up. None when nothing is known (the op then uses its rule)."""
    if os.environ.get("QUANTFORGE_NO_BIR_PLAN") or not hasattr(torch.ops.quantforge, "bir_mk_plan"):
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
        cand = candidates(K, N, sms)
        g = torch.Generator(device=weights.device).manual_seed(0)
        splits, drifted = [], False
        for rows in ROWS:
            x = (torch.rand(rows, K, device=weights.device, generator=g) * 2 - 1).half()
            runs = [(lambda S=S, x=x: ops.bir_decode(x, weights, K, N, S, None, 3)) for S in cand]
            for f in runs:
                f()                                    # first launch of each instantiation out of the timing
            times = _time_two_passes(runs, hot=(x,))
            drifted |= bool(getattr(times, "drifted", False))
            best = min(range(len(cand)), key=lambda i: times[i])
            splits.append(cand[best])
            if os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
                print(f"bir mk plan K={K} N={N} rows={rows}: " + "  ".join(f"S{s} {t * 1e6:.1f}" for s, t in zip(cand, times)), flush=True)
        at._remember(cache, key, ",".join(map(str, splits)), sure=not drifted)
    torch.ops.quantforge.bir_mk_plan(device + (1000 if bits == 3 else 0), K, N, splits)       # 3-bit layers: filed under device + 1000
    return splits


PF_ROWS = (80, 128, 160, 256, 512, 1024, 2048, 4096)     # one per bucket of the C++ op: <= 96, <= 128, <= 192, <= 384, <= 768, <= 1536, <= 3072, more
_PF_KEY_VERSION = 11
PF_SPLIT_ROWS = 384                             # K splits of the prefill kernel are tried up to this row count (past it the row tiles fill the GPU)


def plan_prefill(K: int, N: int, weights: torch.Tensor, measure: bool = True) -> Optional[list[int]]:
    """The tile of the prefill kernel (``bir_gemm_pf``: 1 = 64 x 128, 2 = 128 x 256 (needs N % 256 == 0), 3 = 64 x 128 with 2 stages, 3 blocks per SM; 4 = 64 x 256 with 4 row tiles per warp; 5 / 6 = tiles 1 / 3 with the weights staged in shared memory; plus 8 * the K split, for narrow layers at few rows) for each row bucket of a K x N layer
    whose repacked weights are ``weights``; handed to ``quantforge::bir_pf_plan``. Cached like :func:`plan`. The best tile moves with the shape (RTX 4050:
    4096 x 4096 prefers 64 x 128 up to 1024 rows, 4096 x 12288 already prefers 128 x 256 at 512)."""
    if os.environ.get("QUANTFORGE_NO_BIR_PLAN") or not hasattr(torch.ops.quantforge, "bir_pf_plan"):
        return None
    from . import autotune as at
    from .tile_plan import _time_two_passes

    device = weights.device.index if weights.device.index is not None else torch.cuda.current_device()
    key = f"birpf{_PF_KEY_VERSION}|{torch.cuda.get_device_name(device).replace(' ', '_')}|K{K}|N{N}"
    cache = at._load()
    if key in cache:
        cfgs = [int(v) for v in cache[key].split(",")]
    elif not measure:
        return None
    else:
        ops = torch.ops.quantforge
        cand = [1, 2, 3, 4, 5, 6] if N % 256 == 0 else [1, 3, 5, 6]
        g = torch.Generator(device=weights.device).manual_seed(0)
        cfgs, drifted = [], False
        for rows in PF_ROWS:
            x = (torch.rand(rows, K, device=weights.device, generator=g) * 2 - 1).half()
            splits = [0] + [s for s in (2, 3, 4, 5, 6, 8) if s <= K // 256 and rows <= PF_SPLIT_ROWS]       # at least two 128-groups per slice
            tried = [t + 8 * s for t in cand for s in splits]
            runs = [(lambda c=c, x=x: ops.bir_decode(x, weights, K, N, c, None, 4)) for c in tried]
            for f in runs:
                f()
            times = _time_two_passes(runs, hot=(x,))
            drifted |= bool(getattr(times, "drifted", False))
            cfgs.append(tried[min(range(len(tried)), key=lambda i: times[i])])
            if os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
                print(f"bir pf plan K={K} N={N} rows={rows}: " + "  ".join(f"T{c % 8}/S{max(1, c // 8)} {t * 1e6:.0f}" for c, t in zip(tried, times)), flush=True)
            del x
        at._remember(cache, key, ",".join(map(str, cfgs)), sure=not drifted)
    torch.ops.quantforge.bir_pf_plan(device, K, N, cfgs)
    return cfgs
