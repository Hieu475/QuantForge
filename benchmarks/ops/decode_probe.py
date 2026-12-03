"""Where does a 1..32-row W4A16 GEMM lose time against Marlin, and which schedule would close the gap? Forces one schedule after the other into a private
copy of the plan cache and times each THROUGH THE OP (so with the zeroing, the activation copy and the f32 -> f16 conversion a split-K schedule brings),
like `compare_marlin_ops.py`: a CUDA graph per call, L2 flushed before every replay.

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/ops/decode_probe.py --kn 3584x3584 --kn 18944x3584 --out probe.json

Families: `plain` (one kernel, f16-store epilogue, other column tiles, among them the 32-column blocks the 16-row planner does not try) and `split`
(`split-k` + atomic adds, for every layer shape: the planner takes only K >= 2.5 N at 16 rows and N below a limit; both limits are lifted here).
Row classes: 16 (one plan serves 1..16 rows: timed at M = 1 and M = 16, ranked by their sum) and 32.

Three stages: every candidate once with a one-stage pipeline (screening); other pipeline depths for the best few of each family; then the best of each
family, the plan the op takes today and vLLM's Marlin again in interleaved rounds (a screening winner is partly luck). `kernel` is the GEMM kernel alone, in the same kind of graph: `through op - kernel` is what the helpers cost.
Every candidate is checked against a dense reference, and a candidate counts only if the op really launched it. An experiment: no cache of the user is changed.
Outputs wider than `kfold.MAX_N` only (narrower layers also have K-folding, which this does not model).
"""
import argparse
import json
import os
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantforge.ops.torch_ops as qt  # noqa: E402
from quantforge.planners import atomic_plan, autotune as at, tile_plan  # noqa: E402
from quantforge.ops import kfold  # noqa: E402
from quantforge.compiler.e2e import W4A16GemmAtomic, W4A16GemmF16, dequant_reference, pack_int4  # noqa: E402
from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402

G = 128
ROWS_OF = {16: (1, 16), 32: (32,)}
# (block-tile-n, warp-tile-n, block-tile-k) of the 16-row tile
TILES16 = [(32, 8, 64), (32, 8, 128), (32, 16, 64), (32, 16, 128), (64, 16, 64), (64, 16, 128), (64, 8, 64), (128, 16, 64), (128, 16, 128)]
# (warp-tile-m, block-tile-n, warp-tile-n, block-tile-k) of the 32-row tile
TILES32 = [(16, 32, 16, 64), (16, 32, 16, 128), (32, 32, 16, 64), (16, 64, 32, 64), (32, 64, 16, 64), (32, 64, 16, 128), (32, 64, 32, 64),
           (32, 128, 32, 64), (32, 128, 16, 64)]
SPLITS = (2, 4, 7, 8, 14, 16)
MAX_GRID = 1300          # blocks x split
DEFAULT_PIPE = "smem-stages=1 prefetch-distance=1"
# other pipeline depths, tried on the best schedules only: with one block per SM a call is bound by the latency of the K loop, which more stages could hide
PIPES = ["smem-stages=2 prefetch-distance=1", "smem-stages=3 prefetch-distance=1", "smem-stages=3 prefetch-distance=2", "smem-stages=1 prefetch-distance=0",
         "smem-stages=2 prefetch-distance=0"]


def opts_of(rows, tile):
    if rows == 16:
        bn, wn, bk = tile
        return f"decode=true block-tile-n={bn} warp-tile-n={wn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"
    wm, bn, wn, bk = tile
    return f"block-tile-m=32 warp-tile-m={wm} warp-tile-n={wn} block-tile-n={bn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"


def candidates(rows, K, N, splits):
    out = []
    for tile in TILES16 if rows == 16 else TILES32:
        bn, bk = (tile[0], tile[2]) if rows == 16 else (tile[1], tile[3])
        if N % bn or K % bk:
            continue
        opts = opts_of(rows, tile)
        if N // bn <= MAX_GRID:
            out.append((0, opts))
        for S in splits:
            if K % (S * G) == 0 and (K // S) % bk == 0 and N // bn * S <= MAX_GRID:
                out.append((S, opts))
    return out


# ── forcing a schedule ────────────────────────────────────────────────

BUILT = []                # (split, pipeline options) of every kernel the op built since the last `force`
_atomic_build, _f16_build = W4A16GemmAtomic.build.__func__, W4A16GemmF16.build.__func__


def _spy_atomic(cls, M, K, N, group_size=128, split_k=2, *a, **kw):
    k = _atomic_build(cls, M, K, N, group_size, split_k, *a, **kw)
    BUILT.append((split_k, kw.get("pipeline_opts", "")))
    return k


def _spy_f16(cls, M, K, N, group_size=128, *a, **kw):
    k = _f16_build(cls, M, K, N, group_size, *a, **kw)
    BUILT.append((0, kw.get("pipeline_opts", "")))
    return k


def keys(rows, K, N):
    """The cache keys the op reads for `rows`-row calls of this shape: (split-K key, tile keys)."""
    gpu = tile_plan._gpu()
    atomic = f"atomic{atomic_plan._KEY_VERSION}|{gpu}|g{G}|" + (f"r{rows}|" if rows > 16 else "") + f"K{K}|N{N}"
    tiles = [tile_plan._key(rows, K, N, gpu)]
    if tile_plan.underfilled(rows, K, N):
        tiles.append(tile_plan._key(rows, K, N, gpu, True))
    return atomic, tiles


class Forcer:
    def __init__(self, path):
        self.path = Path(path)
        self.base = json.loads(self.path.read_text())

    def __call__(self, rows, K, N, cand):
        """cand None: the plans as they were; (0, opts): that plain kernel, no split-K; (S, opts): that split-K kernel."""
        d = dict(self.base)
        if cand is not None:
            S, opts = cand
            atomic, tiles = keys(rows, K, N)
            d[atomic] = f"{S}|{opts}" if S else ""
            if not S:
                for k in tiles:
                    d[k] = opts
                d.pop(tile_plan._pipe_key(rows, K, N, tile_plan._gpu()), None)      # it would override the forced tile
        self.path.write_text(json.dumps(d))
        qt.clear_cache()
        BUILT.clear()


def used(cand):
    """Did the op launch the forced schedule (and not a fallback)?"""
    S, opts = cand
    if S:
        return any(s == S and o.startswith(opts) for s, o in BUILT)
    return not any(s for s, _ in BUILT) and any(o.startswith(opts) for _, o in BUILT)


# ── one layer shape ───────────────────────────────────────────────────

class Layer:
    def __init__(self, K, N):
        from vllm import _custom_ops as ops
        from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
        from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
        from vllm.model_executor.layers.quantization.utils.quant_utils import gptq_quantize_weights
        from vllm.scalar_type import scalar_types

        torch.manual_seed(0)
        w = torch.randn(K, N, device="cuda", dtype=torch.float16) / 4
        _, mq, ms, _, _, _ = marlin_quantize(w, scalar_types.uint4b8, G, False)
        ws = marlin_make_workspace_new(w.device)
        _, q_w, s, _, _ = gptq_quantize_weights(w, scalar_types.uint4b8, G, False)
        q = q_w.reshape(K, N).to(torch.int8)
        self.K, self.N = K, N
        self.scale = s.reshape(K // G, N).to(torch.float16).contiguous()
        self.zp = torch.full_like(self.scale, 8, dtype=torch.int8)
        self.packed = pack_int4(q)
        self.dense = dequant_reference(q, self.scale, self.zp).float()
        self.marlin = lambda act: ops.marlin_gemm(act, None, mq, None, ms, None, None, None, None, None, ws, scalar_types.uint4b8, act.shape[0], N, K,
                                                  is_k_full=True, use_atomic_add=False, use_fp32_reduce=True)
        self.acts = {M: torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1 for M in (1, 16, 32)}

    def op(self, M):
        act = self.acts[M]
        return lambda: torch.ops.quantforge.w4a16_gemm(act, self.packed, self.scale, self.zp, G, None, "none")

    def error(self, M, y):
        ref = self.acts[M].float() @ self.dense
        return ((y.float() - ref).abs().max() / ref.abs().max()).item()

    def kernel_alone(self, M):
        """A closure that launches only the GEMM kernel the op has just used for M rows, or None."""
        act = self.acts[M]
        for cache, split in ((qt._kernels_atomic, True), (qt._kernels_f16, False)):
            for k in cache.values():
                if getattr(k, "_fn", None) is None or k.Mp not in (M, 16, 32):
                    continue
                x = act if k.Mp == M else torch.nn.functional.pad(act, (0, 0, 0, k.Mp - M))
                if split:
                    out = torch.zeros(max(k.Mp, 16), self.N, device="cuda", dtype=torch.float32)
                    return lambda k=k, x=x, out=out: k.launch(x, self.packed, self.scale, self.zp, out), k
                out = torch.empty(k.Mp, self.N, device="cuda", dtype=torch.float16)
                return lambda k=k, x=x, out=out: k.launch(x, self.packed, self.scale, self.zp, None, out), k
        return None, None


def screen(layer, force, rows, cand, replays):
    """({M: us through the op}, graphs, kernels kept alive) of one candidate, or a string saying why it does not count."""
    force(rows, layer.K, layer.N, cand)
    times, graphs, keep = {}, {}, []
    try:
        for M in ROWS_OF[rows]:
            BUILT.clear()
            qt.clear_cache()
            run = layer.op(M)
            err = layer.error(M, run())
            if cand is not None and not used(cand):
                return "the op did not launch it (not buildable)"
            if err > 0.01:
                return f"WRONG RESULT at M={M}: relative error {err:.3f}"
            graphs[M] = graph_of(run)
            times[M] = replay_time(graphs[M], layer.acts[M], replays)
            fn, k = layer.kernel_alone(M)
            keep.append((fn, k, list(qt._kernels_atomic.values()), list(qt._kernels_f16.values())))
    except Exception as e:  # noqa: BLE001 - a schedule that cannot be built or run is not a candidate
        return f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
    return times, graphs, keep


def name(cand):
    if cand is None:
        return "today's plan"
    S, opts = cand
    short = opts.replace("block-tile-", "b").replace("warp-tile-", "w").replace(" smem-stages=1 prefetch-distance=1", "").replace("decode=true ", "")
    return (f"split {S:2d} " if S else "plain    ") + short


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", action="append", required=True, metavar="KxN")
    ap.add_argument("--rows", type=int, nargs="+", default=[16, 32], choices=sorted(ROWS_OF))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--finalists", type=int, default=3, help="best split and best plain candidates that go to the final rounds")
    ap.add_argument("--splits", type=int, nargs="+", default=list(SPLITS))
    ap.add_argument("--limit", type=int, default=0, help="screen only the first N candidates (a smoke test)")
    ap.add_argument("--out", default="decode_probe.json")
    a = ap.parse_args()

    # a private copy of the plan cache: today's plans come from it (or are planned into it now), forced schedules are written into it
    tmp = tempfile.mkdtemp(prefix="qf_decode_probe_")
    cache = os.path.join(tmp, "tune.json")
    given = os.environ.get("QUANTFORGE_TUNE_CACHE")
    if given and os.path.exists(given):
        shutil.copy(given, cache)
    os.environ["QUANTFORGE_TUNE_CACHE"] = cache
    shapes = [tuple(int(v) for v in kn.lower().split("x")) for kn in a.kn]
    for K, N in shapes:
        if N <= kfold.MAX_N:
            ap.error(f"{K}x{N}: only outputs wider than {kfold.MAX_N}")
        atomic_plan.preplan(K, N, G)                      # as the plugin does when it loads the weights
    at._store(at._load())
    force = Forcer(cache)
    # from here on every plan is only looked up (`measure=False`); lift the two limits so that a forced split-K plan is also read for these shapes
    atomic_plan.MIN_RATIO, atomic_plan.MAX_N, atomic_plan.MAX_N_SKINNY = 0.0, 1 << 30, 1 << 30
    W4A16GemmAtomic.build, W4A16GemmF16.build = classmethod(_spy_atomic), classmethod(_spy_f16)

    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}, {props.multi_processor_count} SMs; us per call through the op, cold weights", flush=True)
    results = []
    for K, N in shapes:
        layer = Layer(K, N)
        for rows in a.rows:
            Ms = ROWS_OF[rows]
            marlin_graphs = {M: graph_of(lambda M=M: layer.marlin(layer.acts[M])) for M in Ms}
            screened, why = {}, {}
            cands = candidates(rows, K, N, a.splits)
            if a.limit:
                cands = cands[:a.limit]
            score = lambda c: sum(screened[c][0].values())  # noqa: E731
            top = lambda fam: sorted((c for c in screened if c is not None and bool(c[0]) == fam), key=score)[:a.finalists]  # noqa: E731

            def run_all(todo, stage):
                warm()
                for i, cand in enumerate(todo):
                    if i % 12 == 0:
                        warm(0.5)
                    r = screen(layer, force, rows, cand, 20)
                    if isinstance(r, str):
                        why[cand] = r
                        continue
                    screened[cand] = r
                    results.append({"K": K, "N": N, "rows": rows, "stage": stage, "cand": cand, "us": r[0]})

            run_all([None] + cands, "screen")
            run_all([(S, opts.replace(DEFAULT_PIPE, pipe)) for S, opts in top(True) + top(False) for pipe in PIPES], "pipeline")
            best = {fam: top(fam) for fam in (True, False)}
            final = ([None] if None in screened else []) + best[True] + best[False]
            through = {c: {M: float("inf") for M in Ms} for c in final}
            alone = {c: {M: float("inf") for M in Ms} for c in final}
            marlin = {M: float("inf") for M in Ms}
            alone_graphs = {}
            for c in final:
                for M, (fn, _, _, _) in zip(Ms, screened[c][2]):
                    if fn is not None:
                        alone_graphs[c, M] = graph_of(fn)
            for rnd in range(a.rounds):
                warm()
                replay_time(marlin_graphs[Ms[0]], layer.acts[Ms[0]])      # thrown away: the first timing after the warm-up reads slow
                for M in Ms:
                    marlin[M] = min(marlin[M], replay_time(marlin_graphs[M], layer.acts[M]))
                for c in final if rnd % 2 == 0 else final[::-1]:
                    for M in Ms:
                        through[c][M] = min(through[c][M], replay_time(screened[c][1][M], layer.acts[M]))
                        if (c, M) in alone_graphs:
                            alone[c][M] = min(alone[c][M], replay_time(alone_graphs[c, M], layer.acts[M]))
            bad = [v for v in why.values() if v.startswith("WRONG")]
            print(f"\n== {rows}-row class, K={K} N={N}: {len(screened)} schedules measured, {len(why)} not counted" + (f" ({len(bad)} WRONG RESULTS)" if bad else ""))
            for v in sorted(set(bad)):
                print("   " + v + ": " + "; ".join(name(c) for c, w in why.items() if w == v)[:600])
            print("   " + "".join(f"{f'M={M} op':>10}{'kernel':>8}" for M in Ms) + "   schedule")
            print("   " + "".join(f"{marlin[M]:10.1f}{'':>8}" for M in Ms) + "   Marlin")
            for c in sorted(final, key=lambda c: sum(through[c].values())):
                cells = "".join(f"{through[c][M]:10.1f}" + (f"{alone[c][M]:8.1f}" if alone[c][M] < float("inf") else f"{'-':>8}") for M in Ms)
                print(f"   {cells}   {name(c)}")
                results.append({"K": K, "N": N, "rows": rows, "stage": "final", "cand": c, "us": through[c], "kernel_us": alone[c], "marlin_us": marlin})
            if None in through:
                for fam, label in ((True, "split"), (False, "plain")):
                    if best[fam]:
                        c = min(best[fam], key=lambda c: sum(through[c].values()))
                        gain = "  ".join(f"M={M}: {through[None][M] / through[c][M]:.2f}x (Marlin/best {marlin[M] / through[c][M]:.2f}, today {marlin[M] / through[None][M]:.2f})" for M in Ms)
                        print(f"   best {label} against today's plan  {gain}")
            sys.stdout.flush()
            Path(a.out).write_text(json.dumps(results, indent=1) + "\n")
            screened.clear()
            alone_graphs.clear()
            torch.cuda.empty_cache()
        del layer
    shutil.rmtree(tmp, ignore_errors=True)
    print("\nDONE " + a.out)


if __name__ == "__main__":
    main()
