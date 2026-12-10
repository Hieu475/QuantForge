"""Grid of the register-B GEMM kernel (runtime/bir/gemm.cuh) per layer shape and row bucket: the K split and the height of a row block.

Both move with the GPU and the shape more than a rule can follow (RTX 4050, 160 rows: blocks of 32 rows 0.88-1.05 of Marlin, blocks of 64 rows 0.80-0.91), so
they are measured once per (GPU, K, N) on the layer's own repacked weights, at the upper row count of every bucket, cached in the autotune cache, and handed
to the C++ op (``quantforge::bir_plan``), which uses them for every call of that shape; a shape without a plan takes the rules of bir_decode.cu.
``QUANTFORGE_NO_BIR_PLAN=1`` skips the planning.
"""
from __future__ import annotations

import os
from typing import Optional

import torch

ROWS = (8, 16, 32, 48, 64, 80, 96, 112, 128, 160, 192, 256, 384, 512)   # the row buckets of the C++ op; past the last one: S = 1, blocks of 64 rows
_KEY_VERSION = 3
SPLITS = (1, 2, 3, 4, 5, 6, 8, 10, 13, 16)
PART_MAX_BYTES = 1 << 26                                    # f32 partials of one split call


def candidates(K: int, N: int, rows: int, sms: int) -> list[tuple[int, int]]:
    """(S, T) worth timing: row blocks of T <= 4 16-row tiles; S slices of two or more 128-deep chunks each, at most 16 blocks per SM."""
    chunks, rows16 = K // 128, (rows + 15) // 16
    out = []
    for T in range(1, min(4, rows16) + 1):
        zb = (rows16 + T - 1) // T
        blocks = (N // 128) * zb
        for s in SPLITS:
            if s == 1 or (s <= chunks // 2 and blocks * s <= 16 * sms and s * zb * T * 16 * N * 4 <= PART_MAX_BYTES):
                out.append((s, T))
    return out


def _key(K: int, N: int, device: int, bits: int) -> str:
    gpu = torch.cuda.get_device_name(device).replace(" ", "_")
    return f"birgemm{_KEY_VERSION}|{gpu}|K{K}|N{N}" + ("|b3" if bits == 3 else "")


def plan(K: int, N: int, weights: torch.Tensor, measure: bool = True) -> Optional[list[int]]:
    """``S + 64 T`` of every row bucket for a K x N layer whose repacked weights (``bir.for_op``) are ``weights``, handed to the op. Cached;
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
                splits.append(cand[0][0] + 64 * cand[0][1])
                continue
            x = (torch.rand(rows, K, device=weights.device, generator=g) * 2 - 1).half()

            def measure_grids(grids, x=x):
                nonlocal drifted
                runs = [(lambda S=S, T=T, x=x: ops.bir_decode(x, weights, K, N, S, None, T)) for S, T in grids]
                for f in runs:
                    f()                                    # first launch of each instantiation out of the timing
                times = _time_two_passes(runs, hot=(x,))
                drifted |= bool(getattr(times, "drifted", False))
                if os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
                    print(f"bir plan K={K} N={N} rows={len(x)}: " + "  ".join(f"S{s}T{t} {u * 1e6:.1f}" for (s, t), u in zip(grids, times)), flush=True)
                return dict(zip(grids, times))

            # two steps instead of every (S, T): the block heights at one slice and near 3 blocks per SM, then the other slice counts of the two best
            first = []
            for T in sorted({t for _, t in cand}):
                per_slice = (N // 128) * (((rows + 15) // 16 + T - 1) // T)
                near = [s for s, t in cand if t == T and per_slice * s <= 3 * sms]
                first += [(s, T) for s in sorted({1, max(near, default=1)})]
            times = measure_grids(first)
            heights = sorted({t for _, t in first}, key=lambda T: min(u for (_, t), u in times.items() if t == T))[:2]
            rest = [c for c in cand if c[1] in heights and c not in times]
            if rest:
                times = measure_grids([min(times, key=times.get)] + rest)          # the winner so far again: times of one session are compared
            best = min(times, key=times.get)
            splits.append(best[0] + 64 * best[1])
        at._remember(cache, key, ",".join(map(str, splits)), sure=not drifted)
    torch.ops.quantforge.bir_plan(device + (1000 if bits == 3 else 0), K, N, splits)       # 3-bit layers: filed under device + 1000
    return splits
