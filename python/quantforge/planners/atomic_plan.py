"""Split-K with an in-kernel reduction for the long-K, narrow-N decode layers (``down_proj``, ``o_proj``): which split factor and tile.

``e2e.W4A16GemmAtomic`` cuts K into S slices; every block adds its [16 x bn] partial result with ``red.global.add.f32`` into a zeroed f32
buffer (``epilogue=atomic-add``), and one small kernel converts it to f16 (+ bias). Unlike K-folding (``kfold.py``) there is no second copy
of the weights and any 1..16 rows work. The extra work is a memset and the conversion (~1.5 us), so it only pays for layers where the plain
kernel cannot fill the GPU: 8960 x 1536 60 -> 45 us, 4864 x 896 26.7 -> 23 us on the RTX 4050 (Marlin 40.7 / 15.2); 1536 x 1536 and
896 x 896 do not gain and keep the plain kernel. 32 and 64 rows have their own tiles, and so do the 96 .. 256-row buckets of long-K layers
(``_TILES_MID``; planned above 20 SMs and for kernel packs). At 16 rows a GPU above 20 SMs also takes a layer that is not long-K when its column
blocks leave SMs idle (``narrow_decode``). ``plan_atomic`` measures that once per (GPU, shape) and caches the answer in the autotune
cache; ``QUANTFORGE_NO_ATOMIC=1`` turns the whole thing off.
"""
from __future__ import annotations

import os
import re
from typing import Optional

import torch

MAX_N = 2048          # wider outputs fill the GPU with column blocks alone
MIN_RATIO = 2.5       # K / N: only long-K layers
CONVERT_US = 1.5      # memset + f32 -> f16 conversion kernel around the GEMM (measured)
MIN_GAIN = 0.88       # use it only if kernel + conversion take <= 88 % of the plain kernel
_KEY_VERSION = 1
_TILES = [(64, 16, 128), (128, 16, 128), (64, 16, 64), (128, 16, 64), (64, 8, 64)]   # (block-tile-n, warp-tile-n, block-tile-k)
# 32 / 64 rows (the skinny kernels; vLLM at 17..64 concurrent requests): a block holds one core's worth of K-loop latency, so the 16 - 20 column
# blocks of a narrow layer leave every SM with one block that alternates dequantisation and mma; splitting K gives two or three blocks per SM
# that overlap (8960 x 1536: 96 -> 75 us at 64 rows, 83 -> 52 us at 32). Wide outputs lose to the atomics (4096 x 4096 0.80-0.93x), the planner measures.
MAX_N_SKINNY = 3072
_TILES_SKINNY = [(32, 16, 64), (64, 16, 64), (64, 32, 64), (64, 16, 128), (128, 16, 64), (128, 16, 128), (128, 32, 64)]
_SPLITS_SKINNY = (2, 3, 4, 5, 6, 7, 8)
# MAX_N, MAX_N_SKINNY and the largest grid (MAX_BLOCKS) were measured on an RTX 4050 (20 SMs) and grow with the SM count: on an RTX 3090 (82 SMs)
# the N = 3584 / 4608 layers of a 7B model have only 28 / 36 column blocks and split-K is 1.6 - 3.2x faster than the 128-column rule at 32 / 64 rows.
MAX_BLOCKS = 200
BASE_SMS = 20
# 96 .. 256 rows: 32- / 64-row block tiles (block-tile-m, block-tile-n, warp-tile-m, warp-tile-n, block-tile-k), the split-K winners of
# `splitk_probe.py` (removed, see git history and CHANGELOG) for 18944 x 3584 on an RTX 3090 (1.3 - 1.6x over the 128-column rule). Only the long-K layers (K >= MIN_RATIO * N). The
# candidate is timed as the op runs it (zeroing, kernel, f16 conversion): at these row counts the two extra kernels cost far more than `CONVERT_US`.
_TILES_MID = [(32, 64, 16, 32, 64), (32, 64, 32, 16, 64), (64, 64, 32, 32, 64), (64, 128, 32, 64, 64)]
MIN_GAIN_MID = 0.92   # of the plain kernel, for the whole sequence


def sm_scale(device: Optional[int] = None) -> float:
    """How much wider (and larger) a grid this GPU takes than the 20-SM one the limits were measured on; never below 1."""
    device = torch.cuda.current_device() if device is None else device
    return max(1.0, torch.cuda.get_device_properties(device).multi_processor_count / BASE_SMS)


def narrow_decode(N: int, device: Optional[int] = None) -> bool:
    """16 rows of a layer that is not long-K: is split-K worth measuring all the same? Yes on a GPU with more than the 20 SMs `MIN_RATIO` was measured
    on, when even 64-column blocks leave SMs idle. RTX 3090 probe, 3584 x 3584 (56 blocks on 82 SMs), through the op: 25.6 -> 20.5 us at 1 row, 24.6 ->
    22.5 at 16. ``QUANTFORGE_NO_NARROW_SPLIT=1`` restores the old limit (also for plans that are cached or packed)."""
    if os.environ.get("QUANTFORGE_NO_NARROW_SPLIT"):
        return False
    device = torch.cuda.current_device() if device is None else device
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return sms > BASE_SMS and N // 64 < sms


from ..compiler.e2e import recording_paused  # noqa: E402


def tile_opts(bn: int, wn: int, bk: int, rows: int = 16) -> str:
    if rows > 16:
        return f"block-tile-m={rows} warp-tile-m=32 warp-tile-n={wn} block-tile-n={bn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"
    return f"decode=true block-tile-n={bn} warp-tile-n={wn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"


def mid_opts(bm: int, bn: int, wm: int, wn: int, bk: int) -> str:
    return f"block-tile-m={bm} warp-tile-m={wm} warp-tile-n={wn} block-tile-n={bn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"


def cp_async_ok(opts: str) -> bool:
    """Can the 16 x bk activation tile be copied with cp.async (needed for `valid-rows`): the items must split evenly over the threads."""
    g = lambda k: int(re.search(rf"{k}=(\d+)", opts).group(1))  # noqa: E731
    return (16 * g("block-tile-k") // 8) % (32 * g("block-tile-n") // g("warp-tile-n")) == 0


@recording_paused
def plan_atomic(K: int, N: int, group_size: int, device: Optional[int] = None, rows: int = 16, measure: bool = True) -> Optional[tuple]:
    """``(S, opts)`` or None (keep the plain kernel). Measured with cold weights, cached. ``rows``: 16 (the decode tile, 1..16 rows), 32, 64 or a
    mid row bucket (96 .. 256, long-K layers only).
    ``measure=False``: only look the decision up (autotune cache, kernel packs); an unknown shape gives None and nothing is cached. The op uses that: a
    planner starts torch profiler sessions, which must not happen inside an operator call (it corrupts the profiler of the caller); layers are planned
    when they are built (`preplan`)."""
    from . import tile_plan

    mid = rows in tile_plan._MID_ROWS
    if os.environ.get("QUANTFORGE_NO_ATOMIC") or not group_size or K % group_size or not (mid or rows in (16, 32, 64)):
        return None
    if (rows == 16 and N % 64) or (rows > 16 and N % 32):
        return None
    if (mid or rows == 16) and K < MIN_RATIO * N and not (rows == 16 and narrow_decode(N, device)):
        return None
    scale_sms = sm_scale(device)
    if N > (MAX_N if rows == 16 else MAX_N_SKINNY) * scale_sms:
        return None
    from . import autotune as at
    from ..compiler.e2e import W4A16GemmAtomic, pack_int4, prebuild

    device = torch.cuda.current_device() if device is None else device
    gpu = torch.cuda.get_device_name(device).replace(" ", "_")
    key = f"atomic{_KEY_VERSION}|{gpu}|g{group_size}|" + (f"r{rows}|" if rows > 16 else "") + f"K{K}|N{N}"
    cache = at._load()
    if key in cache:
        v = cache[key]
        return None if not v else (int(v.split("|")[0]), v.split("|")[1])
    if not measure:
        return None
    from ..compiler.e2e import _toolchain_available

    if not _toolchain_available():     # nothing to measure with: keep the plain kernel, and do not cache that decision
        return None
    groups = K // group_size
    dev = torch.device("cuda", device)
    g = torch.Generator(device=dev).manual_seed(0)
    x = (torch.rand(rows, K, device=dev, generator=g) * 2 - 1).half()
    q = torch.randint(0, 16, (K, N), device=dev, dtype=torch.int8, generator=g)
    packed = pack_int4(q)
    scale = (torch.rand(groups, N, device=dev, generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (groups, N), device=dev, dtype=torch.int8, generator=g)
    out = torch.zeros(rows, N, device=dev, dtype=torch.float32)
    # the plain kernel (f16-store) launched directly: the op itself would ask for this plan again
    from ..ops import torch_ops
    kf = torch_ops._kernel_f16(rows, K, N, group_size, False)
    if getattr(kf, "_fn", None) is None or kf.Mp != rows:
        return None
    y16 = torch.empty(rows, N, device=dev, dtype=torch.float16)

    def split_run(k):
        if not mid:
            return lambda: k.launch(x, packed, scale, zero, out)

        def whole():                       # as the op: a zeroed f32 buffer, the GEMM, one conversion kernel
            out.zero_()
            k.launch(x, packed, scale, zero, out)
            y16.copy_(out)

        return whole

    runs, labels, extra = [lambda: kf.launch(x, packed, scale, zero, None, y16)], [None], [0.0]
    if mid:
        tiles = [(bn, bk, mid_opts(bm, bn, wm, wn, bk), bm) for bm, bn, wm, wn, bk in _TILES_MID if rows % bm == 0]
        splits, lo = _SPLITS_SKINNY, 20
    else:
        base = _TILES if rows == 16 else _TILES_SKINNY
        tiles = [(bn, bk, tile_opts(bn, wn, bk, rows), rows) for bn, wn, bk in base]
        splits, lo = ((2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16), 24) if rows == 16 else (_SPLITS_SKINNY, 20)
    wanted = []                                       # (split, options) of every candidate
    for bn, bk, opts, bm in tiles:
        if N % bn:
            continue
        blocks = N // bn * (rows // bm if mid else 1)
        # splits that give about 24-200 blocks in total on 20 SMs (that GPU holds 80-100 resident blocks); more on a larger one, and with more row blocks
        top = MAX_BLOCKS * scale_sms * (max(1, rows // 64) if mid else 1)
        wanted += [(S, opts) for S in splits if groups % S == 0 and (K // S) % bk == 0 and lo <= blocks * S <= top]
    prebuild([lambda S=S, o=opts: W4A16GemmAtomic.build(rows, K, N, group_size, S, pipeline_opts=o) for S, opts in wanted])      # compile in parallel
    for S, opts in wanted:
        try:
            k = W4A16GemmAtomic.build(rows, K, N, group_size, S, pipeline_opts=opts)
        except Exception:  # noqa: BLE001 - not buildable: next candidate
            continue
        runs.append(split_run(k))
        labels.append((S, opts))
        add = 0.0 if mid else CONVERT_US * 1e-6
        if rows == 16 and not cp_async_ok(opts):
            add += 1.2e-6                       # the padded activation copy of the non-exact kernel
        extra.append(add)
    raw = tile_plan._time_two_passes(runs, hot=(x,))
    times = [t + e for t, e in zip(raw, extra)]      # everything is built: no compile between two timings
    plain = times[0]
    best = min(zip(times[1:], labels[1:]), key=lambda v: v[0], default=(float("inf"), None))
    if os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
        print(f"atomic plan rows={rows} K={K} N={N}: plain {plain*1e6:.1f} us, best {best[0]*1e6:.1f} us {best[1]}", flush=True)
    choice = best[1] if best[1] is not None and best[0] <= (MIN_GAIN_MID if mid else MIN_GAIN) * plain else None
    at._remember(cache, key, f"{choice[0]}|{choice[1]}" if choice else "", sure=not getattr(raw, "drifted", False))
    return choice


def preplan(K: int, N: int, group_size: int) -> None:
    """Decide the plans of a layer now (at weight loading), not at the first call of that size: that may be inside a CUDA graph capture. Tiles and split-K
    for 16, 32 and 64 rows; for 96 .. 256 rows where `mid` and `split_mid` below say so."""
    if os.environ.get("QUANTFORGE_NO_ATOMIC") or not torch.cuda.is_available():
        return
    from . import tile_plan

    # 96..256 rows (many kernels): planned when a pack is built and, on a large GPU, for the layers whose rule-based grid leaves SMs idle (narrow N)
    # or whose rule is the 128-row tile (N >= 20000: 160 rows compute 256)
    every = os.environ.get("QUANTFORGE_PLAN_MID") == "1"
    large = sm_scale() > 1.0
    mid = tuple(r for r in tile_plan._MID_ROWS if every or tile_plan.underfilled(r, K, N) or (large and tile_plan.padded_rule(r, K, N)))
    for rows in (16, 32, 64) + tuple(mid):      # the tile of the plain kernel first: the atomic plans are measured against it
        try:
            tile_plan.plan_tile(rows, K, N, group_size=group_size)
            tile_plan.plan_pipeline(rows, K, N, group_size=group_size)
        except Exception:  # noqa: BLE001
            pass
    split_mid = tile_plan._MID_ROWS if every or large else ()      # `plan_atomic` takes the long-K layers only
    for rows in (16, 32, 64) + tuple(split_mid):
        try:
            plan_atomic(K, N, group_size, rows=rows)
        except Exception:  # noqa: BLE001 - a planner problem must never stop a model from loading
            pass
