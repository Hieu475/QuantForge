"""How repeatable are the timings the tile planner decides on? Takes the very kernels `tile_plan.plan_tile` compares for a shape (same buffers) and
times all of them again in several rounds, one after the other, in alternating order, with the GPU's clocks sampled after each round.

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/planner_noise.py --kn 3584x37888 --rows 96 128 160 192 --rounds 8

What to read: do all kernels slow down together in the same rounds (a state of the GPU: interleaving the candidates would cancel it) or one by one
(then single comparisons cannot decide a 4 % margin at all), and does the winner of one round stay the winner?
"""
import argparse
import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from quantforge import autotune as at, tile_plan, torch_ops  # noqa: E402
from quantforge.e2e import W4A16Gemm  # noqa: E402


def gpu_state():
    """pstate, SM clock, memory clock, power, temperature of the GPU in use (or "?")."""
    uuid = str(torch.cuda.get_device_properties(0).uuid)
    try:
        r = subprocess.run(["nvidia-smi", "-i", uuid if uuid.startswith("GPU-") else "GPU-" + uuid, "--format=csv,noheader",
                            "--query-gpu=pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu"], capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or "?"
    except Exception:  # noqa: BLE001
        return "?"


def planner_kernels(rows, K, N):
    """Run the planner on an empty cache and keep (label, closure, first timing) of every kernel it times; returns them with its choice."""
    timed, launched = {}, [None]
    real_time, real_build, real_launch = at.event_time, W4A16Gemm.build.__func__, W4A16Gemm.launch

    def build(cls, *a, **kw):
        k = real_build(cls, *a, **kw)
        k.planner_opts = kw.get("pipeline_opts", "")
        return k

    def launch(self, *a):
        launched[0] = getattr(self, "planner_opts", None)
        return real_launch(self, *a)

    def record(fn, *a, **kw):
        t = real_time(fn, *a, **kw)
        timed.setdefault(fn, (launched[0], fn, t))          # the planner may time a closure more than once: keep its first reading
        return t

    with tempfile.TemporaryDirectory() as tmp:
        old = os.environ.get("QUANTFORGE_TUNE_CACHE")
        os.environ["QUANTFORGE_TUNE_CACHE"] = os.path.join(tmp, "tune.json")
        at.event_time, W4A16Gemm.build, W4A16Gemm.launch = record, classmethod(build), launch
        try:
            choice = tile_plan.plan_tile(rows, K, N)
        finally:
            at.event_time, W4A16Gemm.build, W4A16Gemm.launch = real_time, classmethod(real_build), real_launch
            if old is None:
                del os.environ["QUANTFORGE_TUNE_CACHE"]
            else:
                os.environ["QUANTFORGE_TUNE_CACHE"] = old
    return list(timed.values()), choice


def short(opts):
    if not opts:
        return "(128-row default tile)"
    for a, b in (("block-tile-", "b"), ("warp-tile-", "w"), (" smem-stages=1 prefetch-distance=1", "")):
        opts = opts.replace(a, b)
    return opts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", action="append", required=True, metavar="KxN")
    ap.add_argument("--rows", type=int, nargs="+", default=[128])
    ap.add_argument("--rounds", type=int, default=8)
    a = ap.parse_args()
    print(f"{torch.cuda.get_device_name()}, state at start: {gpu_state()}", flush=True)
    for kn in a.kn:
        K, N = (int(v) for v in kn.lower().split("x"))
        for rows in a.rows:
            timed, choice = planner_kernels(rows, K, N)
            if len(timed) < 2:
                print(f"\n== {rows} x {K} x {N}: the planner does not time these rows", flush=True)
                continue
            rule = torch_ops._default_skinny(rows, K, N)
            table, states = [[] for _ in timed], []
            for r in range(a.rounds):
                order = range(len(timed)) if r % 2 == 0 else range(len(timed) - 1, -1, -1)
                for i in order:
                    table[i].append(at.event_time(timed[i][1]) * 1e6)
                states.append(gpu_state())
            print(f"\n== {rows} x {K} x {N}: planner chose {short(choice) if choice else '(the rule)'}", flush=True)
            print("   planner  " + " ".join(f"{'r' + str(r + 1):>6}" for r in range(a.rounds)) + "    min   max/min  kernel")
            for (opts, _, first), ts in zip(timed, table):
                mark = " [rule]" if opts == rule else ""
                print(f"   {first * 1e6:7.1f}  " + " ".join(f"{t:6.1f}" for t in ts)
                      + f"  {min(ts):6.1f}  {max(ts) / min(ts):6.3f}   {short(opts)}{mark}", flush=True)
            names = [short(o) for o, _, _ in timed]
            winners = [names[min(range(len(timed)), key=lambda i: table[i][r])] for r in range(a.rounds)]
            print("   winner of each round: " + "; ".join(f"r{r + 1} #{names.index(w) + 1}" for r, w in enumerate(winners)))
            best = min(range(len(timed)), key=lambda i: min(table[i]))
            print(f"   best by min over rounds: #{best + 1} {names[best]}")
            for r, s in enumerate(states):
                print(f"   state after r{r + 1}: {s}")


if __name__ == "__main__":
    main()
