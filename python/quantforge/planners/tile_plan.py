"""Per-shape tile schedule of the 16-, 32- and 64-row GEMMs.

The default schedules of `torch_ops._SKINNY_OPTS` are the best single choice over a set of shapes, but the best tile of these compute-bound kernels
depends on how the column blocks fall on the SMs and on K: measured with cold weights on the RTX 4050 at 64 rows, a 32-deep K tile with a 64 x 32 warp
tile is 6-10 % faster for 1536 x 17920, 2048 x 16384, 3072 x 16384, 3584 x 18944 and 4096 x 28672 and 14 % faster at K x N = 4096 x 10240, a 64 x 16
warp tile with a 64-deep K tile 3-7 % for 2048 x 22016, 3584 x 37888 and 8192 x 3072; at 32 rows 4096 x 6144 is 21 % faster with a 16-row warp tile (and
the default wins for the long-K layers). ``plan_tile`` measures a handful of schedules once per (GPU, rows, K, N) and keeps the best when it beats the
default by 4 %; the decision lives in the autotune cache (and in kernel packs) and `torch_ops.default_opts` looks it up. ``QUANTFORGE_NO_TILE_PLAN=1`` turns it off.

Candidates are timed by `planner_time`: the median of the samples, with the activations in L2. A second stage, `plan_pipeline`, then tries other depths of the
load pipeline for the planned tile and its K-tile siblings (``QUANTFORGE_NO_PIPE_PLAN=1`` turns it off).

16 rows (decode, N > 2048): the rule (`torch_ops._decode_opts`) takes a 64-deep K tile below N = 8192, which the cp.async copy of the 16 x bk activation tile
cannot split evenly over the threads, so the exact-row kernels of M in {1, 2, 4, 8} (`valid-rows`) cannot be built there and the op copies the activations to a
padded buffer first (one more kernel). The 16-row planner measures the rule on its real path (padded copy included) against the candidates that do support
`valid-rows` and against the other tiles: a 3584 x 4608 / 4096 x 4096 layer is ~4 % faster that way and 1536 x 17920, 3072 x 16384 4.6-6 %.
"""
from __future__ import annotations

import os
import re
from typing import Optional

import torch

from ..compiler.e2e import recording_paused

_KEY_VERSION = 1
# second stage, `plan_pipeline`: other depths of the load pipeline. Every candidate of `plan_tile` runs `smem-stages=1 prefetch-distance=1`; which depth is best
# depends on the tile, and the K tile that wins with a deeper pipeline can be far behind at depth 1 (3584 x 37888, 16 rows, RTX 4050: the 64-deep K tile was
# 28 % slower than the 128-deep one at 1/1 and 8 % faster than it at 3/2), so the K-tile siblings of the planned tile are tried at every depth.
_PIPE_VERSION = 1
_PIPES = ((1, 1), (2, 1), (3, 2), (3, 1), (1, 0))      # (smem-stages, prefetch-distance)
_PIPE_KDEPTHS = (32, 64, 128)
MIN_GAIN_PIPE = 0.97       # of the planned schedule, in the screening and again in a second measurement of the two alone
MIN_GAIN16 = 0.97          # decode: the measurement is a single kernel (+ copy), repeat noise < 1 %
MIN_GAIN = 0.96            # a candidate must take <= 96 % of the default's time (the repeat noise is 1-2 %)
_BASE = "block-tile-n=128 smem-stages=1 prefetch-distance=1"
# (warp-tile-m, warp-tile-n, block-tile-k); block-tile-m is the row count
_CANDIDATES_DECODE = [(bn, wn, bk) for bn in (64, 128) for wn in (16, 32) for bk in (64, 128) if wn <= bn]     # (block-tile-n, warp-tile-n, block-tile-k)
_CANDIDATES = {
    16: [],
    64: [(64, 32, 32), (32, 64, 32), (64, 16, 64), (32, 32, 64), (64, 64, 32)],
    32: [(32, 64, 32), (32, 16, 64), (32, 32, 64), (16, 32, 64), (16, 16, 64), (16, 32, 32)],
}
# 96 .. 256 rows (block-tile-m, warp-tile-m, warp-tile-n, block-tile-k); the empty options (the 128-row default tile) are a candidate too
_MID_ROWS = (96, 128, 160, 192, 224, 256)
_MID_BM64 = [(64, 32, 64, 64), (64, 64, 32, 32), (64, 32, 32, 32), (64, 32, 64, 32), (64, 32, 32, 64)]
_MID_BM32 = [(32, 16, 32, 64), (32, 32, 32, 32), (32, 16, 16, 64), (32, 32, 64, 32), (32, 16, 32, 128)]
for _r in _MID_ROWS:
    _CANDIDATES[_r] = []          # candidates come from `_mid_candidates`


# 32 .. 256 rows on a grid with few blocks for the GPU's SMs (`underfilled`: narrow N on a large GPU): narrower column blocks give the grid more
# blocks. (block-tile-m, block-tile-n, warp-tile-m, warp-tile-n, block-tile-k), the winners of `splitk_probe.py` (removed; CHANGELOG) on an RTX 3090 (82 SMs),
# where the 128-column rule left most SMs idle: the time stayed flat from 128 to 256 rows (8960 x 1536: 264 us, Marlin 74 .. 123).
# "Fewer blocks than SMs" was too strict: 84 blocks on 82 SMs took 152 us at 192 rows (3584 x 3584) against 84 us for the 140 blocks of 160 rows,
# and the probe still gained 1.2 - 1.25x at 1.4 - 2.2 blocks per SM. The planner measures and keeps the rule unless a candidate beats it.
_NARROW_ROWS = (32, 64) + _MID_ROWS
NARROW_BLOCKS_PER_SM = 3
_MID_NARROW64 = [(64, 64, 32, 32, 64), (64, 32, 32, 16, 64)]
_MID_NARROW32 = [(32, 64, 16, 32, 64), (32, 64, 32, 16, 64), (32, 32, 16, 16, 128)]


def _mid_candidates(rows: int) -> list:
    return (_MID_BM64 if rows % 64 == 0 else []) + _MID_BM32


def _narrow_candidates(rows: int) -> list:
    return (_MID_NARROW64 if rows % 64 == 0 else []) + _MID_NARROW32


def _opts_narrow(bm: int, bn: int, wm: int, wn: int, bk: int) -> str:
    return f"block-tile-m={bm} warp-tile-m={wm} warp-tile-n={wn} block-tile-n={bn} smem-stages=1 prefetch-distance=1 block-tile-k={bk}"


def underfilled(rows: int, K: int, N: int, device: Optional[int] = None) -> bool:
    """32 .. 256 rows whose rule-based grid has fewer than `NARROW_BLOCKS_PER_SM` blocks per SM: the narrow-block candidates are worth measuring."""
    if rows not in _NARROW_ROWS or N % 128 or not torch.cuda.is_available():
        return False
    from ..ops import torch_ops
    from ..compiler.e2e import tile_sizes

    bm, bn, _ = tile_sizes(torch_ops._default_skinny(rows, K, N))
    device = torch.cuda.current_device() if device is None else device
    return -(-rows // bm) * -(-N // bn) < NARROW_BLOCKS_PER_SM * torch.cuda.get_device_properties(device).multi_processor_count


def padded_rule(rows: int, K: int, N: int) -> bool:
    """96 .. 256 rows whose rule is the 128-row default tile (N >= 20000): 160 .. 224 rows compute 256. On an RTX 3090, 3584 x 37888 took the same
    ~1150 us from 160 to 256 rows, and 32- / 64-row candidates of `_mid_candidates` 710 us at 160 rows, 745 at 192, 1020 at 256."""
    if rows not in _MID_ROWS:
        return False
    from ..ops import torch_ops
    from ..compiler.e2e import tile_sizes

    return tile_sizes(torch_ops._default_skinny(rows, K, N))[0] == 128


def _opts(rows: int, wm: int, wn: int, bk: int) -> str:
    return f"block-tile-m={rows} warp-tile-m={wm} warp-tile-n={wn} {_BASE} block-tile-k={bk}"


def _opts_mid(bm: int, wm: int, wn: int, bk: int) -> str:
    return f"block-tile-m={bm} warp-tile-m={wm} warp-tile-n={wn} {_BASE} block-tile-k={bk}"


def _opts16(bn: int, wn: int, bk: int) -> str:
    return f"decode=true block-tile-n={bn} warp-tile-n={wn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"


def _key(rows: int, K: int, N: int, gpu: str, narrow: bool = False) -> str:
    # "n": decided with the narrow candidates too (underfilled grids). A separate key, so plans without it (older packs) stay usable.
    # "p": decided against the rule timed with its padded rows (`padded_rule`). Older plans of those shapes were not and are never read: they can be
    # slower than the rule.
    return f"tile{_KEY_VERSION}{'n' if narrow else ''}{'p' if padded_rule(rows, K, N) else ''}|{gpu}|r{rows}|K{K}|N{N}"


def _pipe_key(rows: int, K: int, N: int, gpu: str) -> str:
    return f"pipe{_PIPE_VERSION}|{gpu}|r{rows}|K{K}|N{N}"


def with_pipe(opts: str, stages: int, distance: int) -> str:
    """`opts` with another load-pipeline depth."""
    words = [w for w in opts.split() if not w.startswith(("smem-stages=", "prefetch-distance="))]
    return " ".join(words + [f"smem-stages={stages}", f"prefetch-distance={distance}"])


def pipeline_candidates(base: str, K: int) -> list:
    """`base` (a tile at some depth) and its K-tile siblings, each at every depth of `_PIPES`; `base` itself first."""
    deep = re.search(r"block-tile-k=(\d+)", base)
    tiles = [base]
    if deep:
        tiles += [base.replace(deep.group(0), f"block-tile-k={bk}") for bk in _PIPE_KDEPTHS if bk != int(deep.group(1)) and K % bk == 0]
    return list(dict.fromkeys([base] + [with_pipe(t, s, d) for t in tiles for s, d in _PIPES]))


def _gpu(device: Optional[int] = None) -> str:
    device = torch.cuda.current_device() if device is None else device
    return torch.cuda.get_device_name(device).replace(" ", "_")


def lookup(rows: int, K: int, N: int) -> Optional[str]:
    """The planned schedule of this shape, or None (use the default). Never measures."""
    if os.environ.get("QUANTFORGE_NO_TILE_PLAN") or rows not in _CANDIDATES or not torch.cuda.is_available():
        return None
    from . import autotune as at

    cache, gpu = at._load(), _gpu()
    if not os.environ.get("QUANTFORGE_NO_PIPE_PLAN"):
        deeper = cache.get(_pipe_key(rows, K, N, gpu))
        if deeper:
            return deeper
    v = cache.get(_key(rows, K, N, gpu, True)) if underfilled(rows, K, N) else None
    if v is None:
        v = cache.get(_key(rows, K, N, gpu))
    if v == "default":
        from ..ops import torch_ops

        return torch_ops._prefill_opts(rows, K, N)
    return v or None


def planner_time(run, hot=()) -> float:
    """How the planners time a candidate: the MEDIAN of the samples, with `hot` (the activations) in L2 as they are in a model. The best sample, what the
    planners took before, favours kernels whose time varies: on the RTX 4050, 16 x 3584 x 37888, the planned kernel ran 410 us at best and 437 us in the
    median (p75 448), a deeper pipeline 397 / 400 (p75 402); by the best sample they were equal, in a CUDA graph the second was 9 % faster.
    `QUANTFORGE_PLAN_STAT=min` restores the old measurement (best sample, activations flushed too), to compare the two."""
    from . import autotune as at

    if os.environ.get("QUANTFORGE_PLAN_STAT") == "min":
        return at.event_time(run)
    return at.event_time(run, hot=hot, stat="median")


DRIFT = 1.10               # the same kernel timed in the two passes differs by more than this (median over the kernels): the GPU is not steady


class _Times(list):
    """The timings of `_time_two_passes`; `drifted` says the two passes did not agree even after repeating them."""
    drifted = False


def _time_two_passes(runs: list, hot=()) -> list:
    """The better `planner_time` of each closure over two passes, the second in reverse order. One timing each is not enough to decide a 4 % margin: on an RTX 3090 the
    first one or two timings of a process read 7 - 10 % slow, and a plan made from such a reading was 4.6 % slower in vLLM than the one it rejected
    (`planner_noise.py`, removed; CHANGELOG). With the reverse pass, what was timed first is timed again last.
    The shared RTX 3090 also slows down for minutes at a time (planning 256 rows of 18944 x 3584, the same kernel read 550, 750, 900 and 1680 us in
    successive caches of one process): then the two passes disagree, so they are repeated (3 times at most); if they still disagree the result says
    `drifted` and the planners keep their decision for this process only."""
    for _ in range(3):
        passes = []
        for order in (range(len(runs)), range(len(runs) - 1, -1, -1)):
            t = [0.0] * len(runs)
            for i in order:
                t[i] = planner_time(runs[i], hot)
            passes.append(t)
        times = _Times(min(a, b) for a, b in zip(*passes))
        ratios = sorted(max(a, b) / min(a, b) for a, b in zip(*passes) if min(a, b) > 0)
        times.drifted = bool(ratios) and ratios[len(ratios) // 2] > DRIFT
        if not times.drifted:
            break
    return times


@recording_paused
def plan_tile(rows: int, K: int, N: int, device: Optional[int] = None, group_size: int = 128) -> Optional[str]:
    """Measure the candidate schedules of a `rows`-row GEMM and cache the winner (returns its options, or None when the default stays)."""
    if os.environ.get("QUANTFORGE_NO_TILE_PLAN") or rows not in _CANDIDATES or N % 128 or K % group_size or K % 64:
        return None
    if rows == 16 and N <= 2048:       # the narrow outputs have their own autotuned schedules
        return None
    from . import autotune as at
    from ..ops import torch_ops
    from ..compiler.e2e import W4A16Gemm, _toolchain_available, pack_int4, prebuild

    narrow = underfilled(rows, K, N, device)
    key = _key(rows, K, N, _gpu(device), narrow)
    cache = at._load()
    if key in cache:
        return cache[key] or None
    if not _toolchain_available():
        return None
    device = torch.cuda.current_device() if device is None else device
    dev = torch.device("cuda", device)
    g = torch.Generator(device=dev).manual_seed(0)
    x = (torch.rand(rows, K, device=dev, generator=g) * 2 - 1).half()
    packed = pack_int4(torch.randint(0, 16, (K, N), device=dev, dtype=torch.int8, generator=g))
    scale = (torch.rand(K // group_size, N, device=dev, generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // group_size, N), device=dev, dtype=torch.int8, generator=g)
    out = torch.empty(rows, N, device=dev, dtype=torch.float32)

    def prepare(opts: str, pad_rows: bool = False):
        """A closure that launches the kernel of `opts`, or None when it cannot be built for this shape. `pad_rows`: as the op runs a schedule whose row
        tile does not divide `rows` (the kernel computes the next multiple on zero-padded rows)."""
        try:
            k = W4A16Gemm.build(rows, K, N, group_size=group_size, pad=pad_rows, pipeline_opts=opts, accumulate=False)
        except Exception:  # noqa: BLE001 - not buildable for this shape: not a candidate
            return None
        if (k.Kp, k.Np) != (K, N):
            return None
        xk, outk = x, out
        if k.Mp != rows:
            xk = torch.nn.functional.pad(x, (0, 0, 0, k.Mp - rows))
            outk = torch.empty(k.Mp, N, device=dev, dtype=torch.float32)
        return lambda: k.launch(xk, packed, scale, zero, outk)

    if rows == 16:
        return _plan_decode(K, N, group_size, dev, key, cache, x, packed, scale, zero)

    base_opts = torch_ops._default_skinny(rows, K, N)
    if rows in _MID_ROWS:
        cands = [_opts_mid(*c) for c in _mid_candidates(rows) if K % c[3] == 0]
        cands.append(torch_ops._prefill_opts(rows, K, N))                 # the 128-row default tile
    else:
        cands = [_opts(rows, wm, wn, bk) for wm, wn, bk in _CANDIDATES[rows] if K % bk == 0 and wm <= rows]
    if narrow:
        cands += [_opts_narrow(*c) for c in _narrow_candidates(rows) if K % c[4] == 0 and N % c[1] == 0]
    prebuild([lambda: prepare(base_opts, pad_rows=True)] + [lambda o=opts: prepare(o) for opts in cands if opts != base_opts])      # compile in parallel
    rule = prepare(base_opts, pad_rows=True)      # the 128-row default tile of N >= 20000 computes 256 rows for 160
    runs = [(base_opts, rule)] + [(opts, prepare(opts)) for opts in cands if opts != base_opts]      # build everything before the first timing
    runs = [(opts, run) for opts, run in runs if run is not None]
    times = _time_two_passes([run for _, run in runs], hot=(x,))
    drifted = getattr(times, "drifted", False)
    base = times[0] if rule is not None else float("inf")
    best, best_t = None, float("inf")
    for (opts, _), t in list(zip(runs, times))[1 if rule is not None else 0:]:
        if t < best_t:
            best, best_t = opts, t
    choice = best if best is not None and base < float("inf") and best_t <= MIN_GAIN * base else None      # no rule time, no comparison
    if choice == "":
        choice = "default"                       # the 128-row default tile (empty options) is stored under a name
    if os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
        print(f"tile plan rows={rows} K={K} N={N}: default {base*1e6:.1f} us, best {best_t*1e6:.1f} us {best if choice else '(keep default)'}", flush=True)
        print(f"  built {len(runs)} of {len(cands) + 1} schedules; rule built: {rule is not None}; "
              + ", ".join(f"{o.replace("block-tile-","b").replace("warp-tile-","w")!r} {t*1e6:.1f}" for (o, _), t in zip(runs, times)), flush=True)
    at._remember(cache, key, choice or "", sure=not drifted)
    return choice


def _decode_runs(K, N, G, dev, x, packed, scale, zero):
    """`make(opts)`: a closure that runs a 16-row schedule as the op runs it for one row (M = 1), or None when it cannot be built: the exact-row kernel
    (`valid-rows`) when its activation tile can be copied with cp.async, else the 16-row kernel behind the copy of the row into a padded buffer."""
    from ..compiler.e2e import W4A16GemmF16

    x1 = x[:1].contiguous()
    pad = torch.zeros(16, K, device=dev, dtype=torch.half)
    y = torch.empty(16, N, device=dev, dtype=torch.half)

    def make(opts: str):
        try:
            k = W4A16GemmF16.build(16, K, N, G, bias=False, pipeline_opts=opts, valid_rows=1)
            k.launch(x1, packed, scale, zero, None, y)
            return lambda: k.launch(x1, packed, scale, zero, None, y)
        except Exception:  # noqa: BLE001 - no exact-row kernel for this tile (or not buildable): the padded path
            pass
        try:
            k = W4A16GemmF16.build(16, K, N, G, bias=False, pipeline_opts=opts)
        except Exception:  # noqa: BLE001
            return None

        def padded():
            pad[:1].copy_(x1)
            k.launch(pad, packed, scale, zero, None, y)

        return padded

    return make


def _plan_decode(K, N, G, dev, key, cache, x, packed, scale, zero):
    """16 rows: time each schedule as the op runs it for one row (`_decode_runs`)."""
    from . import autotune as at
    from ..ops import torch_ops
    from ..compiler.e2e import prebuild

    make = _decode_runs(K, N, G, dev, x, packed, scale, zero)
    rule = torch_ops._decode_opts(N)
    cands = [_opts16(bn, wn, bk) for bn, wn, bk in _CANDIDATES_DECODE if not (N % bn or K % bk)]
    everything = [rule] + [c for c in cands if c != rule]
    prebuild([lambda o=opts: make(o) for opts in everything])
    runs = [(opts, make(opts)) for opts in everything]      # build everything before the first timing
    runs = [(opts, run) for opts, run in runs if run is not None]
    times = _time_two_passes([run for _, run in runs], hot=(x[:1],))
    timed = dict(zip((opts for opts, _ in runs), times))
    base = timed.get(rule, float("inf"))
    best, best_t = None, float("inf")
    for opts in cands:
        if timed.get(opts, float("inf")) < best_t:
            best, best_t = opts, timed[opts]
    choice = best if best is not None and best != rule and best_t <= MIN_GAIN16 * base else None
    if os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
        print(f"tile plan rows=16 K={K} N={N}: rule {base*1e6:.1f} us, best {best_t*1e6:.1f} us {best if choice else '(keep the rule)'}", flush=True)
    at._remember(cache, key, choice or "", sure=not getattr(times, "drifted", False))
    return choice


@recording_paused
def plan_pipeline(rows: int, K: int, N: int, device: Optional[int] = None, group_size: int = 128) -> Optional[str]:
    """Second stage, after `plan_tile`: would the planned tile (or a K-tile sibling of it) be faster with another load-pipeline depth? Returns the new
    options, or None when the planned schedule stays. Cached under its own key, so caches and packs without it stay valid, and
    `QUANTFORGE_NO_PIPE_PLAN=1` gives the schedules of the first stage alone."""
    if (os.environ.get("QUANTFORGE_NO_TILE_PLAN") or os.environ.get("QUANTFORGE_NO_PIPE_PLAN") or rows not in _CANDIDATES or N % 128 or K % group_size
            or K % 64 or (rows == 16 and N <= 2048)):
        return None
    from . import autotune as at
    from ..ops import torch_ops
    from ..compiler.e2e import W4A16GemmF16, _toolchain_available, pack_int4, prebuild

    key = _pipe_key(rows, K, N, _gpu(device))
    cache = at._load()
    if key in cache:
        return cache[key] or None
    if not _toolchain_available():
        return None
    planned = torch_ops.default_opts(rows, K, N)      # no pipeline decision yet: what the first stage left
    if "block-tile" not in planned:                    # the 128-row default tile (empty options) has its own pipeline
        return None
    device = torch.cuda.current_device() if device is None else device
    dev = torch.device("cuda", device)
    g = torch.Generator(device=dev).manual_seed(0)
    x = (torch.rand(rows, K, device=dev, generator=g) * 2 - 1).half()
    packed = pack_int4(torch.randint(0, 16, (K, N), device=dev, dtype=torch.int8, generator=g))
    scale = (torch.rand(K // group_size, N, device=dev, generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // group_size, N), device=dev, dtype=torch.int8, generator=g)
    if rows == 16:
        make = _decode_runs(K, N, group_size, dev, x, packed, scale, zero)
    else:
        y = torch.empty(2 * rows, N, device=dev, dtype=torch.half)
        padded_x = torch.nn.functional.pad(x, (0, 0, 0, rows))

        def make(opts: str):                           # the f16-store kernel the op launches, on padded rows when its row tile does not divide `rows`
            try:
                bm = re.search(r"block-tile-m=(\d+)", opts)
                Mp = -(-rows // int(bm.group(1))) * int(bm.group(1)) if bm else rows
                k = W4A16GemmF16.build(Mp, K, N, group_size, bias=False, pipeline_opts=opts)
            except Exception:  # noqa: BLE001 - not buildable: not a candidate
                return None
            xk = x if Mp == rows else padded_x[:Mp].contiguous()
            return lambda: k.launch(xk, packed, scale, zero, None, y[:Mp])

    deeper = pipeline_candidates(planned, K)
    prebuild([lambda o=opts: make(o) for opts in deeper])
    runs = [(opts, make(opts)) for opts in deeper]      # build everything before the first timing
    runs = [(opts, run) for opts, run in runs if run is not None]
    choice, drifted = None, False
    if runs and runs[0][0] == planned and len(runs) > 1:
        times = _time_two_passes([run for _, run in runs], hot=(x,))
        drifted = getattr(times, "drifted", False)
        i = min(range(1, len(runs)), key=times.__getitem__)
        if times[i] <= MIN_GAIN_PIPE * times[0]:
            # the best of many noisy timings is partly luck: the two alone, once more
            again = _time_two_passes([runs[0][1], runs[i][1]], hot=(x,))
            drifted = drifted or getattr(again, "drifted", False)
            if again[1] <= MIN_GAIN_PIPE * again[0]:
                choice = runs[i][0]
            if os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
                print(f"pipe plan rows={rows} K={K} N={N}: planned {times[0]*1e6:.1f} / {again[0]*1e6:.1f} us, best {times[i]*1e6:.1f} / "
                      f"{again[1]*1e6:.1f} us {runs[i][0] if choice else '(not confirmed)'}", flush=True)
        elif os.environ.get("QUANTFORGE_PLAN_VERBOSE"):
            print(f"pipe plan rows={rows} K={K} N={N}: planned {times[0]*1e6:.1f} us, best {times[i]*1e6:.1f} us (keep the planned)", flush=True)
    at._remember(at._load(), key, choice or "", sure=not drifted)
    return choice
