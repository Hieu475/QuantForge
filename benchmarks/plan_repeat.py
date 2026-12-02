"""Does planning one row bucket of one layer from an empty cache give the same schedule each time, and is it as fast as the schedule of another cache?
For `--fresh` empty caches: `atomic_plan.preplan` (what the plugin does at weight loading), then what that cache holds for `--rows` of the shape and
the time of the op with it; then the same with the entries for that shape and row count taken from `--base`. Several CUDA graphs per side, sides
interleaved, first timing after each warm-up thrown away.

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/plan_repeat.py --base results/split16/tune.json --kn 18944x3584 --rows 256 --fresh 4
"""
import argparse
import json
import os
import statistics
import sys
import tempfile
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantforge.torch_ops as qt  # noqa: E402
from quantforge import atomic_plan  # noqa: E402
from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402
from decode_probe import G, Layer  # noqa: E402


def entries(cache, rows, K, N):
    tag = f"r{rows}|K{K}|N{N}"
    return {k: v for k, v in cache.items() if k.endswith(tag) or f"|{tag}" in k or k.endswith(f"|K{K}|N{N}") and rows <= 16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--kn", required=True)
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--fresh", type=int, default=4)
    ap.add_argument("--graphs", type=int, default=3)
    a = ap.parse_args()
    K, N = (int(v) for v in a.kn.lower().split("x"))
    path = Path(tempfile.mkdtemp(prefix="qf_plan_repeat_")) / "tune.json"
    os.environ["QUANTFORGE_TUNE_CACHE"] = str(path)
    base = json.loads(Path(a.base).read_text())
    sides = {}
    for i in range(a.fresh):
        path.write_text("{}")
        qt.clear_cache()
        atomic_plan.preplan(K, N, G)
        sides[f"fresh{i + 1}"] = json.loads(path.read_text())
    sides["base"] = {k: v for k, v in base.items() if k.endswith(f"|K{K}|N{N}")}
    layer = Layer(K, N)
    layer.acts[a.rows] = torch.rand(a.rows, K, device="cuda", dtype=torch.float16) * 2 - 1
    graphs, keep = {s: [] for s in sides}, []
    for i in range(a.graphs):
        for s in (list(sides) if i % 2 == 0 else list(sides)[::-1]):
            path.write_text(json.dumps(sides[s]))
            qt.clear_cache()
            run = layer.op(a.rows)
            if layer.error(a.rows, run()) > 0.01:
                raise SystemExit(f"WRONG RESULT: {s}")
            graphs[s].append(graph_of(run))
            keep.append((run, list(qt._kernels.values()), list(qt._kernels_f16.values()), list(qt._kernels_atomic.values())))
    order = [(s, i) for i in range(a.graphs) for s in (list(sides) if i % 2 == 0 else list(sides)[::-1])]
    times = {k: [] for k in order}
    for rnd in range(3):
        warm(0.5)
        replay_time(graphs[list(sides)[0]][0], layer.acts[a.rows])
        for s, i in order if rnd % 2 == 0 else order[::-1]:
            times[s, i].append(replay_time(graphs[s][i], layer.acts[a.rows]))
    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}, {props.multi_processor_count} SMs; {a.rows} rows, {K}x{N}; us through the op, cold weights")
    for s in sides:
        per = [statistics.median(times[s, i]) for i in range(a.graphs)]
        held = {k.split("|")[0]: v for k, v in sides[s].items() if f"r{a.rows}|" in k}
        print(f"  {s:7s} {statistics.median(per):8.1f} [{min(per):.1f}..{max(per):.1f}]   holds: " +
              ("; ".join(f"{k}={v[:70]!r}" for k, v in sorted(held.items())) or "nothing for this row count"))
    print("DONE plan_repeat")


if __name__ == "__main__":
    main()
