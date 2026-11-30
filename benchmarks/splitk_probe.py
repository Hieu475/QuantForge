"""Why is the W4A16 GEMM slow at 96-256 rows on some shapes of a GPU with many SMs? Times four families of schedules per shape:

  rule    the schedule the op uses without a plan (`torch_ops._default_skinny`), run as the op runs it: when the rows are not a multiple of its
          row tile (the 128-row default tile of N >= 20000 at 160 rows) the kernel computes the next multiple on zero-padded activations
  chunks  the rows cut into 128- / 64- / 32-row pieces, each with its rule, launched back to back (160 = 128 + 32): no new schedule needed
  plain   one kernel, other block tiles (narrower column blocks give the grid more blocks; 32-row tiles need no row padding)
  split   the K reduction split over `S` blocks that add into the f32 output (`split-k`, `epilogue=atomic-add`)

    QUANTFORGE_BUILD_DIR=<build> python benchmarks/splitk_probe.py --kn 8960x1536 --kn 1536x1536 --rows 96 128 192 256

Cold weights, CUDA events, best of N (`autotune.event_time`). "blocks" = grid size. The split times include the f32 -> f16 conversion
estimate of the planner (`atomic_plan.CONVERT_US`, measured for 16 rows: an underestimate at more rows) but not the zeroing of the output.
No family includes the activation copy of a padded kernel. Every winner is checked against a dense reference. An experiment: it changes no plan cache and no default.
"""
import argparse
import sys
import warnings
from pathlib import Path

import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from quantforge import atomic_plan, autotune as at, tile_plan, torch_ops  # noqa: E402
from quantforge.e2e import W4A16Gemm, W4A16GemmAtomic, dequant_reference, pack_int4, tile_sizes  # noqa: E402

G = 128
# (block-tile-m, block-tile-n, warp-tile-m, warp-tile-n, block-tile-k)
TILES = [(64, 128, 32, 64, 64), (32, 128, 16, 32, 64), (64, 64, 32, 32, 64), (32, 64, 16, 32, 64), (32, 64, 32, 16, 64),
         (64, 32, 32, 16, 64), (32, 32, 16, 16, 128), (32, 32, 32, 16, 64)]
SPLITS = (2, 4, 5, 7, 10, 14)


def opts_of(bm, bn, wm, wn, bk):
    return f"block-tile-m={bm} warp-tile-m={wm} warp-tile-n={wn} block-tile-n={bn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"


def planner_tiles(M):
    """The one-kernel candidates of `tile_plan` for M rows that `TILES` does not have (tried without split-K)."""
    mid = [(bm, 128, wm, wn, bk) for bm, wm, wn, bk in tile_plan._mid_candidates(M)] if M in tile_plan._MID_ROWS else []
    return [t for t in dict.fromkeys(mid + tile_plan._narrow_candidates(M)) if t not in TILES]


def chunk_rows(M):
    """M cut greedily into 128-, 64- and 32-row pieces, or None when that is a single piece or leaves rows over."""
    parts, left = [], M
    for r in (128, 64, 32):
        while left >= r:
            parts.append(r)
            left -= r
    return parts if left == 0 and len(parts) > 1 else None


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

            def checked(label, run, rows_out):
                """Seconds of `run`, or None when the first M rows it leaves in `rows_out` are wrong."""
                t = at.event_time(run)
                rows_out.zero_()
                run()
                torch.cuda.synchronize()
                err = ((rows_out[:M] - ref).abs().max() / ref.abs().max()).item()
                if not err <= 5e-3:          # also catches a NaN error
                    print(f"  WRONG RESULT {label}: relative error {err:.2e}", flush=True)
                    return None
                return t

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
                    t = checked(f"{kind} S={S} {opts}", lambda: k.launch(x, packed, scale, zero, out), out)
                except Exception as e:  # noqa: BLE001
                    errors.setdefault(f"{kind}: {str(e).splitlines()[0][:150]}", opts)
                    return None
                if t is None:
                    return None
                return t + (atomic_plan.CONVERT_US * 1e-6 if S > 1 else 0), (M // bm) * (N // bn) * S

            def measure_rule():
                """(seconds, blocks, rows the kernel computes) of the rule as the op runs it, or None."""
                opts = torch_ops._default_skinny(M, K, N)
                try:
                    k = W4A16Gemm.build(M, K, N, group_size=G, pad=True, pipeline_opts=opts, accumulate=False)
                    if (k.Kp, k.Np) != (K, N):
                        errors.setdefault(f"rule: needs K / N padding ({k.Kp} x {k.Np})", opts)
                        return None
                    xp, outp = x, out
                    if k.Mp != M:
                        xp = torch.nn.functional.pad(x, (0, 0, 0, k.Mp - M))
                        outp = torch.zeros(k.Mp, N, device=dev, dtype=torch.float32)
                    t = checked(f"rule {opts!r}", lambda: k.launch(xp, packed, scale, zero, outp), outp)
                except Exception as e:  # noqa: BLE001
                    errors.setdefault(f"rule: {str(e).splitlines()[0][:150]}", opts)
                    return None
                bm, bn, _ = tile_sizes(opts)
                return None if t is None else (t, (k.Mp // bm) * (N // bn), k.Mp)

            def measure_chunks(parts):
                """Seconds of the rows in pieces, each with the rule of its row count, or None."""
                launches, off = [], 0
                try:
                    for r in parts:
                        k = W4A16Gemm.build(r, K, N, group_size=G, pad=False, pipeline_opts=torch_ops._default_skinny(r, K, N), accumulate=False)
                        launches.append((k, x[off:off + r], out[off:off + r]))
                        off += r

                    def run():
                        for k, xr, outr in launches:
                            k.launch(xr, packed, scale, zero, outr)

                    return checked(f"chunks {parts}", run, out)
                except Exception as e:  # noqa: BLE001
                    errors.setdefault(f"chunks: {str(e).splitlines()[0][:150]}", str(parts))
                    return None

            base = measure_rule()
            best = {}
            for tile in TILES + planner_tiles(M):
                opts = opts_of(*tile)
                for S in (1,) + (SPLITS if tile in TILES else ()):
                    kind = "plain" if S == 1 else "split"
                    r = measure(kind, opts, S)
                    if r and (kind not in best or r[0] < best[kind][0]):
                        best[kind] = (r[0], r[1], S, tile)
            parts = chunk_rows(M)
            chunked = measure_chunks(parts) if parts else None

            def against_rule(t):
                return f", {base[0] / t:.2f}x of the rule" if base else ""

            head = f"{M:4d} x {K:5d} x {N:5d}"
            if base is None:
                print(f"{head}  rule    not run", flush=True)
            else:
                padded = f", padded to {base[2]} rows" if base[2] != M else ""
                print(f"{head}  rule {base[0] * 1e6:7.1f} us ({base[1]} blocks{padded})", flush=True)
            if chunked is not None:
                print(f"      chunks {chunked * 1e6:6.1f} us (rows {' + '.join(map(str, parts))}{against_rule(chunked)})", flush=True)
            for kind, (t, blocks, S, tile) in sorted(best.items()):
                print(f"      {kind:5s} {t * 1e6:7.1f} us ({blocks} blocks{against_rule(t)})  S={S} tile(bm,bn,wm,wn,bk)={tile}", flush=True)
            for msg, opts in list(errors.items())[:3]:
                print(f"      (not run) {msg}  [{opts}]", flush=True)

if __name__ == "__main__":
    main()
