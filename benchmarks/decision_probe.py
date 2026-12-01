"""Is the split-K decision of a layer repeatable, and is it right? For each (shape, rows) of a plan cache:

1. The real planner (`atomic_plan.plan_atomic`) decides again and again, each trial on a copy of the cache without that one decision, so against the
   same planned plain kernel. Right before it times, the GPU is left as it is, idle for 2 s (as during a compilation) or busy with dense matmuls.
   Per trial: the ratio best split / plain it decided on, and the ratio of the same two kernels sampled alternately (A B B A ...).
2. 200 single samples of the plain kernel: their quantiles (two levels?).
3. The truth: the op with the plain kernel against the op with the most frequent best split, several CUDA graphs per side in alternating order, the
   first timing after each warm-up thrown away.

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/decision_probe.py --base <tune.json> --kn 3584x4608 --rows 32 64
"""
import argparse
import collections
import json
import os
import statistics
import sys
import tempfile
import time
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import quantforge.torch_ops as qt  # noqa: E402
from quantforge import atomic_plan, autotune as at, tile_plan  # noqa: E402
from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402
from decode_probe import G, Layer, keys  # noqa: E402

STATES = ("none", "idle", "dense")


def put_gpu_into(state, dense):
    if state == "idle":
        time.sleep(2.0)
    elif state == "dense":
        end = time.time() + 0.5
        while time.time() < end:
            dense @ dense
            torch.cuda.synchronize()


def sample(fn, hot):
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    at._flush_l2()
    for t in hot:
        t.max()
    e0.record()
    fn()
    e1.record()
    e1.synchronize()
    return e0.elapsed_time(e1) * 1e3          # us


def alternating(a, b, hot, n=40):
    """Medians of two closures sampled in the order a b b a a b ...: both see the same states of the GPU."""
    out = ([], [])
    a()
    b()
    for i in range(n):
        for j in (0, 1) if i % 2 == 0 else (1, 0):
            out[j].append(sample((a, b)[j], hot))
    return statistics.median(out[0]), statistics.median(out[1])


def planner_trials(rows, K, N, base, trials, dense, path):
    key = keys(rows, K, N)[0]
    real, got, now = tile_plan._time_two_passes, {}, ["none"]

    def spy(runs, hot=()):
        put_gpu_into(now[0], dense)
        times = real(runs, hot)
        if len(runs) > 2:                     # the split-K comparison: runs[0] is the plain kernel
            best = min(range(1, len(runs)), key=lambda i: times[i])
            put_gpu_into(now[0], dense)
            pa, pb = alternating(runs[0], runs[best], hot)
            one = sorted(sample(runs[0], hot) for _ in range(200))
            got.update(plain=times[0] * 1e6, best=times[best] * 1e6, pa=pa, pb=pb, quantiles=[one[int(q * 199)] for q in (.05, .25, .5, .75, .95)])
        return times

    tile_plan._time_two_passes = spy
    out = []
    try:
        for t in range(trials):
            now[0] = STATES[t % len(STATES)]
            path.write_text(json.dumps({k: v for k, v in base.items() if k != key}))
            qt.clear_cache()
            got.clear()
            choice = atomic_plan.plan_atomic(K, N, G, rows=rows)
            if not got:
                return []
            stored = json.loads(path.read_text()).get(key, "")
            extra = 0.0 if rows in tile_plan._MID_ROWS else atomic_plan.CONVERT_US
            # the spy sees the raw times: the planner adds its conversion estimate to the split ones afterwards
            seq, alt = (got["best"] + extra) / got["plain"], (got["pb"] + extra) / got["pa"]
            r = dict(got, state=now[0], seq=seq, alt=alt, taken=choice is not None, choice=stored)
            out.append(r)
            print(f"  trial {t:2d} [{r['state']:5s}] planner: plain {r['plain']:6.1f}  best split/plain {seq:.3f} {'TAKEN' if r['taken'] else '     '}  "
                  f"alternating: plain {r['pa']:6.1f}  ratio {alt:.3f}  | 200 plain samples, quantiles 5/25/50/75/95 %: "
                  + " ".join(f"{q:.1f}" for q in r["quantiles"]), flush=True)
    finally:
        tile_plan._time_two_passes = real
    return out


def best_split(rows, K, N, base, path):
    """``"S|opts"`` of the split the planner ranks first, also where it does not take it (the margin is lifted for one more run)."""
    key = keys(rows, K, N)[0]
    gains = atomic_plan.MIN_GAIN, atomic_plan.MIN_GAIN_MID
    atomic_plan.MIN_GAIN = atomic_plan.MIN_GAIN_MID = 1e9
    picks = collections.Counter()
    try:
        for _ in range(3):
            path.write_text(json.dumps({k: v for k, v in base.items() if k != key}))
            qt.clear_cache()
            atomic_plan.plan_atomic(K, N, G, rows=rows)
            picks[json.loads(path.read_text()).get(key, "")] += 1
    finally:
        atomic_plan.MIN_GAIN, atomic_plan.MIN_GAIN_MID = gains
    return picks.most_common(1)[0][0]


def through_op(layer, rows, base, split, path, graphs=4, rounds=3):
    key = keys(rows, layer.K, layer.N)[0]
    layer.acts.setdefault(rows, torch.rand(rows, layer.K, device="cuda", dtype=torch.float16) * 2 - 1)
    made, keep = {"plain": [], "split": []}, []
    for i in range(graphs):
        for side in ("plain", "split") if i % 2 == 0 else ("split", "plain"):
            path.write_text(json.dumps(dict(base, **{key: "" if side == "plain" else split})))
            qt.clear_cache()
            run = layer.op(rows)
            err = layer.error(rows, run())
            if err > 0.01:
                raise SystemExit(f"WRONG RESULT: {side} {layer.K}x{layer.N} rows={rows}: relative error {err:.3f}")
            made[side].append(graph_of(run))
            keep.append((run, list(qt._kernels_atomic.values()), list(qt._kernels_f16.values())))
    order = [(s, i) for i in range(graphs) for s in (("plain", "split") if i % 2 == 0 else ("split", "plain"))]
    times = {k: [] for k in order}
    for rnd in range(rounds):
        warm(0.5)
        replay_time(made["plain"][0], layer.acts[rows])      # thrown away: the first timing after the warm-up reads slow
        for s, i in order if rnd % 2 == 0 else order[::-1]:
            times[s, i].append(replay_time(made[s][i], layer.acts[rows]))
    return {s: [statistics.median(times[s, i]) for i in range(graphs)] for s in made}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="a plan cache that holds the planned plain kernels (e.g. from a vLLM run)")
    ap.add_argument("--kn", action="append", required=True, metavar="KxN")
    ap.add_argument("--rows", type=int, nargs="+", default=[32, 64])
    ap.add_argument("--trials", type=int, default=15)
    a = ap.parse_args()
    base = json.loads(Path(a.base).read_text())
    path = Path(tempfile.mkdtemp(prefix="qf_decision_probe_")) / "tune.json"
    os.environ["QUANTFORGE_TUNE_CACHE"] = str(path)
    dense = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    props = torch.cuda.get_device_properties(0)
    print(f"{props.name}, {props.multi_processor_count} SMs; times in us", flush=True)
    for kn in a.kn:
        K, N = (int(v) for v in kn.lower().split("x"))
        layer = None
        for rows in a.rows:
            print(f"\n== {rows} rows, K={K} N={N}", flush=True)
            trials = planner_trials(rows, K, N, base, a.trials, dense, path)
            if not trials:
                print("   the planner has no split-K candidates for this shape")
                continue
            for field, ratio, label in (("plain", "seq", "planner (today)"), ("pa", "alt", "alternating")):
                r, v = [t[ratio] for t in trials], [t[field] for t in trials]
                gain = atomic_plan.MIN_GAIN_MID if rows in tile_plan._MID_ROWS else atomic_plan.MIN_GAIN
                print(f"   SUMMARY {label:15s}: split/plain {min(r):.3f} .. {max(r):.3f}, plain read {min(v):.1f} .. {max(v):.1f}, "
                      f"would take the split in {sum(x <= gain for x in r)}/{len(r)} trials (margin {gain})", flush=True)
            split = best_split(rows, K, N, base, path)
            layer = layer or Layer(K, N)
            per = through_op(layer, rows, base, split, path)
            med = {s: statistics.median(v) for s, v in per.items()}
            verdict = "split faster" if max(per["split"]) < min(per["plain"]) else "split slower" if min(per["split"]) > max(per["plain"]) else "overlap"
            print(f"   THROUGH OP: plain {med['plain']:.1f} [{min(per['plain']):.1f}..{max(per['plain']):.1f}]   split {med['split']:.1f} "
                  f"[{min(per['split']):.1f}..{max(per['split']):.1f}]   split/plain time {med['split'] / med['plain']:.3f}   {verdict}   ({split.split('|')[0]} x K)", flush=True)
        del layer
        torch.cuda.empty_cache()
    print("\nDONE decision_probe")


if __name__ == "__main__":
    main()
