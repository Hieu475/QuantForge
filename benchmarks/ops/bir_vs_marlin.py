"""Register-B kernels (`bir_decode` variant 2: the decode op; variant 4: prefill) against Marlin per layer shape and row count, weights cold, CUDA-graph replays,
sides interleaved. ``dec`` runs the swapped / medium kernel (<= 64 rows), ``pf`` the prefill kernel.

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/ops/bir_vs_marlin.py --kn 1536x2048 --kn 1536x8960 --rows 32 64 128
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_marlin_ops import build, graph_of, replay_time, warm  # noqa: E402

from quantforge.ops import bir  # noqa: E402
from quantforge.planners import bir_plan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", action="append", required=True)
    ap.add_argument("--rows", type=int, nargs="+", default=[32, 48, 64, 96, 128, 256])
    ap.add_argument("--rounds", type=int, default=3)
    a = ap.parse_args()
    ops = torch.ops.quantforge
    for kn in a.kn:
        K, N = map(int, kn.lower().split("x"))
        _, _, w4a16, _ = build(8, K, N)
        packed, s, zp = w4a16.weights
        S = bir.splits(K, N)
        rb = bir.for_op(packed, s, zp, S)
        bir_plan.plan(K, N, rb)
        bir_plan.plan_prefill(K, N, rb)
        for M in a.rows:
            act, marlin, _, _ = build(M, K, N)
            sides = {"marlin": marlin, "pf": lambda: ops.bir_decode(act, rb, K, N, 0, None, 4)}
            if M <= 64:
                sides["dec"] = lambda: ops.bir_decode(act, rb, K, N, S, None, 2)
            gs = {k: graph_of(f) for k, f in sides.items()}
            best = {k: float("inf") for k in gs}
            for r in range(a.rounds):
                warm(0.5)
                replay_time(gs["marlin"], act)
                for k in list(gs)[:: 1 if r % 2 == 0 else -1]:
                    best[k] = min(best[k], replay_time(gs[k], act))
            print(f"{M:4d}x{K:5d}x{N:6d}  " + "  ".join(f"{k} {v:7.1f} us ({best['marlin'] / v:.2f}x)" for k, v in best.items()), flush=True)


if __name__ == "__main__":
    main()
