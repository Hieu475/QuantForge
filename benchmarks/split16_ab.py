"""A/B through the op of the 16-row split-K that `atomic_plan.narrow_decode` allows beyond long-K layers: one plan cache for both sides; side `off` sets
QUANTFORGE_NO_NARROW_SPLIT=1, which hides those plans. A CUDA graph per call, L2 flushed before every replay, sides in alternating order.
One graph per side is not enough: with the SAME kernel on both sides, two graphs read up to 10 % apart on an RTX 4050. So each side is captured
`--graphs` times, in alternation; a side's value is the median of its graphs (each the median of the rounds), and a cell is called faster or slower
only when every graph of one side beats every graph of the other. The first timing after each warm-up reads slow and is thrown away. Cells whose two sides launch the same kernel are the A/A control.
Every result is checked against a dense reference.

    QUANTFORGE_TUNE_CACHE=<cache> QUANTFORGE_BUILD_DIR=<build> python benchmarks/split16_ab.py --kn 3584x3584 --kn 3584x4608
"""
import argparse
import os
import statistics
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantforge.torch_ops as qt  # noqa: E402
from quantforge import atomic_plan  # noqa: E402
from quantforge.e2e import W4A16GemmAtomic  # noqa: E402
from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402
from decode_probe import G, Layer  # noqa: E402

SPLITS = []                      # split factor of every split-K kernel built since the last clear
_build = W4A16GemmAtomic.build.__func__


def _spy(cls, M, K, N, group_size=128, split_k=2, *a, **kw):
    k = _build(cls, M, K, N, group_size, split_k, *a, **kw)
    SPLITS.append(split_k)
    return k


def side_graph(layer, M, off):
    """(graph, split factor or 0, relative error) of the op with the new plans hidden (`off`) or visible."""
    os.environ.pop("QUANTFORGE_NO_NARROW_SPLIT", None)
    if off:
        os.environ["QUANTFORGE_NO_NARROW_SPLIT"] = "1"
    qt.clear_cache()
    SPLITS.clear()
    run = layer.op(M)
    err = layer.error(M, run())
    graph = graph_of(run)
    return graph, (SPLITS[-1] if SPLITS else 0), err, (run, list(qt._kernels_atomic.values()), list(qt._kernels_f16.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", action="append", required=True, metavar="KxN")
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8, 16], help="activation rows (all served by the 16-row plan)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--graphs", type=int, default=4, help="independent captures of each side")
    a = ap.parse_args()
    os.environ.pop("QUANTFORGE_NO_NARROW_SPLIT", None)
    shapes = [tuple(int(v) for v in kn.lower().split("x")) for kn in a.kn]
    for K, N in shapes:
        atomic_plan.preplan(K, N, G)              # plans what the cache lacks, as the plugin does at weight loading
    W4A16GemmAtomic.build = classmethod(_spy)
    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}, {props.multi_processor_count} SMs; us per call through the op, cold weights", flush=True)
    wrong, tally = 0, {}
    for K, N in shapes:
        layer = Layer(K, N)
        for M in a.rows:
            layer.acts.setdefault(M, torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1)
            sides = {True: [], False: []}
            for i in range(a.graphs):                       # captures in the order off on | on off | ...: neither side is always first
                for off in (True, False) if i % 2 == 0 else (False, True):
                    sides[off].append(side_graph(layer, M, off))
            order = [(off, i) for i in range(a.graphs) for off in ((True, False) if i % 2 == 0 else (False, True))]
            marlin = graph_of(lambda: layer.marlin(layer.acts[M]))
            times = {key: [] for key in order}
            marlin_times = []
            for rnd in range(a.rounds):
                warm(0.5)
                replay_time(marlin, layer.acts[M])          # thrown away: the first timing after the warm-up reads slow
                for off, i in order if rnd % 2 == 0 else order[::-1]:
                    times[off, i].append(replay_time(sides[off][i][0], layer.acts[M]))
                marlin_times.append(replay_time(marlin, layer.acts[M]))
            per = {off: [statistics.median(times[off, i]) for i in range(a.graphs)] for off in (True, False)}
            t = {off: statistics.median(per[off]) for off in per}
            verdict = "faster" if max(per[False]) < min(per[True]) else "slower" if min(per[False]) > max(per[True]) else "overlap"
            split = {off: sides[off][0][1] for off in sides}
            err = {off: max(x[2] for x in sides[off]) for off in sides}
            wrong += sum(e > 0.01 for e in err.values())
            kind = "same kernel" if split[True] == split[False] else "other kernel"
            tally.setdefault((kind, verdict), []).append(t[True] / t[False])
            print(f"K={K} N={N} M={M:2d}: off {t[True]:7.1f} [{min(per[True]):.1f}..{max(per[True]):.1f}] (split {split[True]})   "
                  f"on {t[False]:7.1f} [{min(per[False]):.1f}..{max(per[False]):.1f}] (split {split[False]})   on/off speed {t[True] / t[False]:.3f}x {verdict}   "
                  f"Marlin {statistics.median(marlin_times):7.1f}   rel err off {err[True]:.1e} on {err[False]:.1e}", flush=True)
        del layer
        torch.cuda.empty_cache()
    for (kind, verdict), ratios in sorted(tally.items()):
        print(f"{kind:12s} {verdict:8s}: {len(ratios):2d} cells, on/off speed {min(ratios):.3f}x .. {max(ratios):.3f}x")
    print("WRONG RESULTS" if wrong else "DONE split16_ab")
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
