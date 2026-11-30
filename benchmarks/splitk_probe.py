"""Why is the W4A16 GEMM slow at 96-256 rows on narrow outputs of a GPU with many SMs? Times three families of schedules per shape:

  rule    the schedule the op uses without a plan (`torch_ops._default_skinny`)
  plain   one kernel, other block tiles (narrower column blocks give the grid more blocks)
  split   the K reduction split over `S` blocks that add into the f32 output (`split-k`, `epilogue=atomic-add`)

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/splitk_probe.py --kn 8960x1536 --kn 1536x1536 --rows 96 128 192 256

Cold weights, CUDA events, best of N (`autotune.event_time`). "blocks" = grid size. The split times include the f32 -> f16 conversion
estimate of the planner (`atomic_plan.CONVERT_US`, measured for 16 rows: an underestimate at more rows) but not the zeroing of the output.
Every winner is checked against a dense reference. An experiment: it changes no plan cache and no default.
"""
import argparse
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from quantforge import atomic_plan, autotune as at, torch_ops  # noqa: E402
from quantforge.e2e import W4A16Gemm, W4A16GemmAtomic, dequant_reference, pack_int4, tile_sizes  # noqa: E402

G = 128
# (block-tile-m, block-tile-n, warp-tile-m, warp-tile-n, block-tile-k)
TILES = [(64, 128, 32, 64, 64), (32, 128, 16, 32, 64), (64, 64, 32, 32, 64), (32, 64, 16, 32, 64), (32, 64, 32, 16, 64),
         (64, 32, 32, 16, 64), (32, 32, 16, 16, 128), (32, 32, 32, 16, 64)]
SPLITS = (2, 4, 5, 7, 10, 14)


def opts_of(bm, bn, wm, wn, bk):
    return f"block-tile-m={bm} warp-tile-m={wm} warp-tile-n={wn} block-tile-n={bn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kn", action="append", required=True, metavar="KxN")
    ap.add_argument("--rows", type=int, nargs="+", default=[96, 128, 192, 256])
    a = ap.parse_args()
    dev = torch.device("cuda")
    print(f"{torch.cuda.get_device_name()}, {torch.cuda.get_device_properties(0).multi_processor_count} SMs", flush=True)
    for kn in a.kn:
        K, N = (int(v) for v in kn.lower().split("x"))
        for M in a.rows:
            g = torch.Generator(device=dev).manual_seed(0)
            x = (torch.rand(M, K, device=dev, generator=g) * 2 - 1).half()
            q = torch.randint(0, 16, (K, N), device=dev, dtype=torch.int8, generator=g)
            packed = pack_int4(q)
            scale = (torch.rand(K // G, N, device=dev, generator=g) * 0.1 + 0.01).half()
            zero = torch.randint(0, 16, (K // G, N), device=dev, dtype=torch.int8, generator=g)
            ref = x.float() @ dequant_reference(q, scale, zero).float()
            out = torch.zeros(M, N, device=dev, dtype=torch.float32)
            errors = {}

            def measure(kind, opts, S):
                """(seconds, blocks) of one candidate, or None when it cannot be built for this shape."""
                bm, bn, bk = tile_sizes(opts)
                if M % bm or N % bn or (K // S) % bk or K % (S * G):
                    return None
                try:
                    if S == 1:
                        k = W4A16Gemm.build(M, K, N, group_size=G, pad=False, pipeline_opts=opts, accumulate=False)
                    else:
                        k = W4A16GemmAtomic.build(M, K, N, G, S, pipeline_opts=opts)
                    run = lambda: k.launch(x, packed, scale, zero, out)  # noqa: E731
                    t = at.event_time(run) + (atomic_plan.CONVERT_US * 1e-6 if S > 1 else 0)
                    out.zero_()
                    run()
                    torch.cuda.synchronize()
                except Exception as e:  # noqa: BLE001
                    errors.setdefault(f"{kind}: {str(e).splitlines()[0][:150]}", opts)
                    return None
                err = ((out - ref).abs().max() / ref.abs().max()).item()
                if not err <= 5e-3:          # also catches a NaN error
                    print(f"  WRONG RESULT {kind} S={S} {opts}: relative error {err:.2e}", flush=True)
                    return None
                return t, (M // bm) * (N // bn) * S

            rule = torch_ops._default_skinny(M, K, N)
            base = measure("rule", rule, 1)
            best = {}
            for tile in TILES:
                opts = opts_of(*tile)
                for S in (1,) + SPLITS:
                    kind = "plain" if S == 1 else "split"
                    r = measure(kind, opts, S)
                    if r and (kind not in best or r[0] < best[kind][0]):
                        best[kind] = (r[0], r[1], S, tile)
            head = f"{M:4d} x {K:5d} x {N:5d}"
            if base is None:
                print(f"{head}  the rule did not build", flush=True)
                continue
            print(f"{head}  rule {base[0] * 1e6:7.1f} us ({base[1]} blocks)", flush=True)
            for kind, (t, blocks, S, tile) in sorted(best.items()):
                print(f"      {kind:5s} {t * 1e6:7.1f} us ({blocks} blocks, {base[0] / t:.2f}x of the rule)  S={S} tile(bm,bn,wm,wn,bk)={tile}", flush=True)
            for msg, opts in list(errors.items())[:3]:
                print(f"      (not run) {msg}  [{opts}]", flush=True)


if __name__ == "__main__":
    main()
