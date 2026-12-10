"""3-bit against 4-bit register-B decode (`bir_decode` variant 2, the op the vLLM plugin calls), weights cold in DRAM (L2 flushed before each replay), through CUDA-graph
replays; sides interleaved. Same random values 0..7 in both formats.

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/ops/bits_ab.py --kn 4096x4096 --kn 4096x12288 --rows 1 4 8 16 32 64
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
from quantforge.ops import bir  # noqa: E402
from quantforge.quantize.quant import pack_int4  # noqa: E402
from quantforge.planners import bir_plan  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", action="append", required=True)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4, 8, 16, 32, 64])
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    ops = torch.ops.quantforge
    for kn in a.kn:
        K, N = map(int, kn.lower().split("x"))
        g = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randint(0, 8, (K, N), device="cuda", dtype=torch.int8, generator=g)
        scale = (torch.rand(K // 128, N, device="cuda", generator=g) * 0.1 + 0.01).half()
        zero = torch.randint(0, 8, (K // 128, N), device="cuda", dtype=torch.int8, generator=g)
        S = bir.splits(K, N)
        w4, w3 = bir.for_op(pack_int4(q), scale, zero, S, bits=4), bir.for_op(pack_int4(q), scale, zero, S, bits=3)
        for w in (w4, w3):
            bir_plan.plan(K, N, w)
        for M in a.rows:
            act = (torch.rand(M, K, device="cuda", generator=g) * 2 - 1).half()
            sides = {b: (lambda w=w: ops.bir_decode(act, w, K, N, S, None, 2)) for b, w in (("4bit", w4), ("3bit", w3))}
            err = (sides["3bit"]().float() - sides["4bit"]().float()).abs().max().item()
            assert err < 1e-2 * sides["4bit"]().float().abs().max().item() + 1e-2, err
            gs = {k: graph_of(f) for k, f in sides.items()}
            t = {k: [] for k in gs}
            for r in range(a.rounds):
                warm(0.3)
                for k in list(gs)[:: 1 if r % 2 == 0 else -1]:
                    t[k].append(replay_time(gs[k], act))
            c = {k: min(v) for k, v in t.items()}
            print(f"{K:6d}x{N:5d} rows={M:3d}: 4-bit {c['4bit']:7.1f} us  3-bit {c['3bit']:7.1f} us  3/4 = {c['3bit'] / c['4bit']:.2f}", flush=True)


if __name__ == "__main__":
    main()
