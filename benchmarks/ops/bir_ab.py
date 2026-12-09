"""The experimental register-B decode kernel (`bir_decode`, 1..16 rows; variant 3, the medium-batch kernel, 1..64) against Marlin and the compiled W4A16 op, through the same CUDA-graph replays as `compare_marlin_ops.py`
(weights cold: L2 flushed before each replay; and warm: the graph replayed first), sides interleaved, the first replay thrown away. Time of the whole op (partial sums + reduction to f16).

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/ops/bir_ab.py --kn 3584x3584 --kn 18944x3584 --rows 1 16 --splits 2 4 7 14
"""
import argparse
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_marlin_ops import build, graph_of, replay_time, warm  # noqa: E402


def warm_time(g, n=40):
    ts = []
    for _ in range(n):
        for _ in range(2):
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
    ap.add_argument("--kn", action="append", required=True)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--splits", type=int, nargs="+", default=[2, 4, 7, 14])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--variants", type=int, nargs="+", default=[0, 1], help="0: activations through shared memory; 1: in registers (K permuted); 2: 1 with the mma operands swapped (past 16 rows: "
                    "the medium kernel with its own split, 'birauto'); 3: the medium kernel (in-block K split over 4 warps), 1..64 rows")
    a = ap.parse_args()
    ops = torch.ops.quantforge
    for kn in a.kn:
        K, N = map(int, kn.lower().split("x"))
        for M in a.rows:
            act, marlin, w4a16, _ = build(M, K, N)
            packed, s, zp = w4a16.weights
            ref = w4a16().float()
            sides = {"marlin": marlin, "w4a16": w4a16}
            for v in a.variants:
                w = ops.bir_repack(packed, s, zp, min(v, 1))     # variants 1, 2, 3, 5.. share the weights
                if (v < 2 and M > 16) or (v == 2 and M > 16 and "birauto" in sides):
                    continue
                if v == 2 and M > 16:
                    f = (lambda w=w: ops.bir_decode(act, w, K, N, 1, None, 2))
                    err = (f().float() - ref).abs().max().item() / ref.abs().max().item()
                    assert err < 5e-3, ("auto", err)
                    sides["birauto"] = f
                    continue
                for S in a.splits:
                    if (K // 128) % S == 0:
                        f = (lambda S=S, w=w, v=v: ops.bir_decode(act, w, K, N, S, None, v))
                        err = (f().float() - ref).abs().max().item() / ref.abs().max().item()
                        assert err < 5e-3, (v, S, err)
                        sides[f"bir{'rasmxyzwn'[v]}{S}"] = f
            for f in sides.values():
                for _ in range(3):
                    f()
            gs = {k: graph_of(f) for k, f in sides.items()}
            cold, hot = {k: [] for k in gs}, {k: [] for k in gs}
            for r in range(a.rounds):
                warm(0.5)
                replay_time(gs["w4a16"], act)                                  # thrown away
                for k in list(gs)[:: 1 if r % 2 == 0 else -1]:
                    cold[k].append(replay_time(gs[k], act))
                    hot[k].append(warm_time(gs[k]))
            c, h = {k: min(v) for k, v in cold.items()}, {k: min(v) for k, v in hot.items()}
            best = min((k for k in c if k.startswith("bir")), key=c.get)
            print(f"{K:6d}x{N:5d} rows={M:3d}: cold  marlin {c['marlin']:6.1f}  w4a16 {c['w4a16']:6.1f}  " + "  ".join(f"{k} {c[k]:6.1f}" for k in c if k.startswith("bir"))
                  + f"  | best {best}: {c['marlin'] / c[best]:.2f} of Marlin (w4a16 {c['marlin'] / c['w4a16']:.2f})")
            print(f"{'':20s} warm  marlin {h['marlin']:6.1f}  w4a16 {h['w4a16']:6.1f}  " + "  ".join(f"{k} {h[k]:6.1f}" for k in h if k.startswith("bir")), flush=True)


if __name__ == "__main__":
    main()
