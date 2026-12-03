"""Two builds of `quantforge-opt` against each other, through the W4A16 op and on the same plans.

    QUANTFORGE_TUNE_CACHE=<tune.json> python benchmarks/ops/compiler_ab.py --old <build dir> --new <build dir> --kn 18944x3584 --rows 1 16 32 64

Sides: O (old build), N (new build), N2 (new build again: the A/A control). Several CUDA graphs per side, alternating order, the first timing
after each warm-up thrown away; "+" / "-" (faster / slower) only where the ranges of the graphs of two sides do not overlap. `cold` flushes L2
before every call, as `compare_marlin_ops.py`; `--warm` replays the graph first, so that weights that fit stay in L2: DRAM then does not hide
what the kernel itself costs (an RTX 4050 is limited by its DRAM on most layers of a model, an RTX 3090 much less). Every kernel is checked
against a dense reference. The plan cache is copied: nothing of the caller's is changed. `ld.global` counts the global loads in the PTX of the
kernel each side launched, a check that the two sides really run different code.
"""
import argparse
import os
import re
import shutil
import statistics
import sys
import tempfile
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
os.environ["QUANTFORGE_NO_KERNEL_CACHE"] = "1"        # each side must compile with its own build
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantforge.ops.torch_ops as qt  # noqa: E402
from quantforge.planners import atomic_plan  # noqa: E402
from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402
from decode_probe import G, Layer  # noqa: E402

GRAPHS = 3


def warm_time(g, act, n=30):
    ts = []
    for _ in range(n):
        g.replay()
        g.replay()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        g.replay()
        b.record()
        torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000)
    return statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--kn", action="append", required=True, metavar="KxN")
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 16, 32, 64, 128])
    ap.add_argument("--warm", action="store_true")
    a = ap.parse_args()
    sides = {"O": a.old, "N": a.new, "N2": a.new}
    cache = os.path.join(tempfile.mkdtemp(prefix="qf_compiler_ab_"), "tune.json")
    given = os.environ.get("QUANTFORGE_TUNE_CACHE")
    if given and os.path.exists(given):
        shutil.copy(given, cache)
    os.environ["QUANTFORGE_TUNE_CACHE"] = cache
    timer = warm_time if a.warm else replay_time
    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}, {props.multi_processor_count} SMs; {'warm' if a.warm else 'cold'} weights; us through the op", flush=True)
    for kn in a.kn:
        K, N = (int(v) for v in kn.lower().split("x"))
        layer = Layer(K, N)
        os.environ["QUANTFORGE_BUILD_DIR"] = a.new
        atomic_plan.preplan(K, N, G)                       # the plans both sides use (looked up from the copy; missing ones are measured with N)
        for M in a.rows:
            layer.acts.setdefault(M, torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1)
            act = layer.acts[M]
            ref = act.float() @ layer.dense
            graphs, keep, loads = {s: [] for s in sides}, [], {}
            for i in range(GRAPHS):
                for s in list(sides) if i % 2 == 0 else list(sides)[::-1]:
                    os.environ["QUANTFORGE_BUILD_DIR"] = sides[s]
                    qt.clear_cache()
                    run = lambda: torch.ops.quantforge.w4a16_gemm(act, layer.packed, layer.scale, layer.zp, G, None, "none")  # noqa: E731
                    y = run()
                    err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
                    if err > 0.01:
                        raise SystemExit(f"WRONG RESULT: side {s} {kn} rows={M}: relative error {err:.3f}")
                    split = [k for k in qt._kernels_atomic.values() if getattr(k, "_fn", None)]
                    used = split or [k for k in qt._kernels_f16.values() if getattr(k, "_fn", None)]
                    loads[s] = ("split" if split else "plain", len(re.findall(r"\sld\.global", "".join(used[-1].compiled.ptx.values()))) if used else -1)
                    graphs[s].append(graph_of(run))
                    keep.append((run, list(qt._kernels_atomic.values()), list(qt._kernels_f16.values()), list(qt._kernels.values())))
            times = {(s, i): [] for s in sides for i in range(GRAPHS)}
            order = [(s, i) for i in range(GRAPHS) for s in (list(sides) if i % 2 == 0 else list(sides)[::-1])]
            for rnd in range(3):
                warm(0.5)
                timer(graphs["N"][0], act)                 # thrown away: the first timing after the warm-up reads slow
                for s, i in order if rnd % 2 == 0 else order[::-1]:
                    times[s, i].append(timer(graphs[s][i], act))
            per = {s: [statistics.median(times[s, i]) for i in range(GRAPHS)] for s in sides}
            med = {s: statistics.median(v) for s, v in per.items()}

            def cmp(x, y):
                sign = "+" if max(per[y]) < min(per[x]) else "-" if min(per[y]) > max(per[x]) else "="
                return f"{med[x] / med[y]:.3f}x {sign}"

            print(f"{K:6d}x{N:5d} rows={M:3d} {loads['N'][0]:5s} ld.global O/N {loads['O'][1]:3d}/{loads['N'][1]:3d} | O {med['O']:7.1f} N {med['N']:7.1f} | "
                  f"N against O {cmp('O', 'N')} | A/A {cmp('N', 'N2')}", flush=True)
        del layer
        torch.cuda.empty_cache()
    print("DONE compiler_ab")


if __name__ == "__main__":
    main()
