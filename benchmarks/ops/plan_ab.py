"""A/B of planner versions through the op: each side plans the shapes into its OWN plan cache under its own settings, then the kernels each side makes the op
launch are timed against each other. The measurement is independent of the one a planner decided with (that one is partly luck).

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/ops/plan_ab.py --kn 3584x37888 --kn 4096x11008 --rows 16 32 64 --marlin

Sides (`--sides`):
  old     the planner as it was: best sample of each candidate with cold activations, no pipeline stage (`QUANTFORGE_PLAN_STAT=min`,
          `QUANTFORGE_NO_PIPE_PLAN=1`; the 16-row planner times in two passes on every side, so this side is not worse than the old one)
  median  candidates timed by their median with hot activations, no pipeline stage
  pipe    median, and the pipeline-depth stage (`tile_plan.plan_pipeline`): the default

Per (shape, rows): a CUDA graph of the op for each side, L2 flushed before every replay (activations hot), the sides in alternating order over the rounds, the
best median of the replays. 16 rows are timed at M = 1 and M = 16. Where all sides launch the same kernels nothing is measured. Results are checked against
a dense reference. Outputs of `kfold.MAX_N` columns or fewer only from 32 rows on. `--marlin` adds vLLM's Marlin GEMM to the same rounds. No cache of the user is changed
(`QUANTFORGE_TUNE_CACHE` is NOT used as a start: every side plans from nothing).
"""
import argparse
import json
import math
import os
import shutil
import sys
import tempfile
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

import decode_probe as dp  # noqa: E402
import quantforge.ops.torch_ops as qt  # noqa: E402
from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402
from quantforge.planners import atomic_plan, tile_plan  # noqa: E402
from quantforge.ops import kfold  # noqa: E402
from quantforge.compiler.e2e import W4A16GemmAtomic, W4A16GemmF16  # noqa: E402

SIDES = {"old": {"QUANTFORGE_PLAN_STAT": "min", "QUANTFORGE_NO_PIPE_PLAN": "1"}, "median": {"QUANTFORGE_NO_PIPE_PLAN": "1"}, "pipe": {}}
SWITCHES = ("QUANTFORGE_PLAN_STAT", "QUANTFORGE_NO_PIPE_PLAN", "QUANTFORGE_TUNE_CACHE")


def use(side: str, tmp: str):
    for k in SWITCHES:
        os.environ.pop(k, None)
    os.environ.update(SIDES[side])
    os.environ["QUANTFORGE_TUNE_CACHE"] = os.path.join(tmp, f"tune_{side}.json")


def summary(results, sides):
    for new, old in [(s, sides[0]) for s in sides[1:]] + ([(sides[2], sides[1])] if len(sides) > 2 else []):
        ratios = [r["us"][old] / r["us"][new] for r in results]
        differ = [r["us"][old] / r["us"][new] for r in results if r["launched"][old] != r["launched"][new]]
        if not ratios:
            continue
        gm = math.exp(sum(map(math.log, ratios)) / len(ratios))
        line = f"{new:>6} against {old:<6}: geomean speed {gm:.3f}x over {len(ratios)} measured cells"
        if differ:
            line += (f"; {len(differ)} with other kernels: median {sorted(differ)[len(differ) // 2]:.3f}x, worst {min(differ):.3f}x, best {max(differ):.3f}x, "
                     f"{sum(d > 1.02 for d in differ)} faster and {sum(d < 0.98 for d in differ)} slower by more than 2 %")
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", action="append", required=True, metavar="KxN")
    ap.add_argument("--rows", type=int, nargs="+", default=[16, 32, 64])
    ap.add_argument("--sides", nargs="+", default=["old", "median", "pipe"], choices=sorted(SIDES))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--marlin", action="store_true")
    ap.add_argument("--out", default="plan_ab.json")
    ap.add_argument("--keep", help="directory to keep the plan caches of the sides in")
    a = ap.parse_args()
    tmp = a.keep or tempfile.mkdtemp(prefix="qf_plan_ab_")
    os.makedirs(tmp, exist_ok=True)
    W4A16GemmAtomic.build, W4A16GemmF16.build = classmethod(dp._spy_atomic), classmethod(dp._spy_f16)
    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}, {props.multi_processor_count} SMs; us per call through the op, cold weights; sides: {' '.join(a.sides)}", flush=True)
    results, skipped = [], 0
    for kn in a.kn:
        K, N = (int(v) for v in kn.lower().split("x"))
        if N <= kfold.MAX_N and min(a.rows) <= 16:          # the plugin may K-fold them there, which this does not model
            ap.error(f"{K}x{N}: outputs of {kfold.MAX_N} columns or fewer only from 32 rows")
        took = {}
        for s in a.sides:
            use(s, tmp)
            t0 = time.time()
            atomic_plan.preplan(K, N, dp.G)                       # as the plugin at weight loading
            for rows in a.rows:                                   # rows `preplan` leaves out on this GPU
                tile_plan.plan_tile(rows, K, N, group_size=dp.G)
                tile_plan.plan_pipeline(rows, K, N, group_size=dp.G)
            took[s] = time.time() - t0
        print(f"\n== K={K} N={N}   planning took " + ", ".join(f"{s} {t:.0f} s" for s, t in took.items()), flush=True)
        layer = dp.Layer(K, N)
        for rows in a.rows:
            for M in (1, 16) if rows == 16 else (rows,):
                if M not in layer.acts:
                    layer.acts[M] = torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1
                graphs, kept, launched = {}, [], {}
                for s in a.sides:
                    use(s, tmp)
                    qt.clear_cache()
                    dp.BUILT.clear()
                    run = layer.op(M)
                    err = layer.error(M, run())
                    if err > 0.01:
                        raise SystemExit(f"WRONG RESULT: {s} rows={rows} M={M} K={K} N={N}: relative error {err:.3f}")
                    graphs[s] = graph_of(run)
                    launched[s] = sorted(set(dp.BUILT))
                    kept.append((list(qt._kernels_atomic.values()), list(qt._kernels_f16.values())))
                if all(launched[s] == launched[a.sides[0]] for s in a.sides):
                    skipped += 1
                    print(f"   rows {rows:3d} M={M:3d}:  same kernels on all sides", flush=True)
                    continue
                if a.marlin:
                    graphs["Marlin"] = graph_of(lambda: layer.marlin(layer.acts[M]))
                best = {n: float("inf") for n in graphs}
                for r in range(a.rounds):
                    warm()
                    replay_time(graphs[a.sides[0]], layer.acts[M])      # thrown away: the first timing after the warm-up reads slow
                    for n in list(graphs) if r % 2 == 0 else list(graphs)[::-1]:
                        best[n] = min(best[n], replay_time(graphs[n], layer.acts[M]))
                line = f"   rows {rows:3d} M={M:3d}:  " + "  ".join(f"{s} {best[s]:7.1f}" for s in a.sides)
                line += "   " + " ".join(f"{s}/{a.sides[0]} {best[a.sides[0]] / best[s]:.3f}x" for s in a.sides[1:])
                if a.marlin:
                    line += f"   Marlin {best['Marlin']:7.1f} (" + ", ".join(f"{s} {best['Marlin'] / best[s]:.2f}" for s in a.sides) + ")"
                print(line, flush=True)
                for s in a.sides:
                    print(f"        {s:>6}: " + "; ".join(dp.name((S, o)) for S, o in launched[s]), flush=True)
                results.append({"K": K, "N": N, "rows": rows, "M": M, "us": best, "launched": {s: [list(v) for v in launched[s]] for s in a.sides}})
        Path(a.out).write_text(json.dumps(results, indent=1) + "\n")
        del layer
        torch.cuda.empty_cache()
    print(f"\n{len(results)} cells measured, {skipped} with the same kernels on all sides")
    summary(results, a.sides)
    Path(a.out).write_text(json.dumps(results, indent=1) + "\n")
    if not a.keep:
        shutil.rmtree(tmp, ignore_errors=True)
    print("DONE " + a.out)


if __name__ == "__main__":
    main()
