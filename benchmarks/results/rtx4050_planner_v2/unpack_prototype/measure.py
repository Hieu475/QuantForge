"""Old against new unpack (see swap.py) on a set of W4A16 f16-store kernels: first exactness against a dense reference, then CUDA graphs with cold weights,
alternating rounds, next to vLLM's Marlin."""
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, "python")
sys.path.insert(0, "benchmarks")
import torch  # noqa: E402

import decode_probe as dp  # noqa: E402
import swap  # noqa: E402
from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402
from quantforge import e2e  # noqa: E402

D = "decode=true block-tile-n={n} warp-tile-n=16 block-tile-k={k} smem-stages={s} prefetch-distance={p}"
T = "block-tile-m={bm} warp-tile-m={wm} warp-tile-n={wn} block-tile-n={bn} block-tile-k={k} smem-stages={s} prefetch-distance={p}"
CASES = [
    (16, 3584, 3584, D.format(n=128, k=128, s=1, p=1)),
    (16, 3584, 37888, D.format(n=128, k=64, s=3, p=2)),
    (16, 18944, 3584, D.format(n=128, k=128, s=1, p=1)),
    (32, 3584, 3584, T.format(bm=32, wm=32, wn=16, bn=64, k=64, s=2, p=1)),
    (32, 3584, 37888, T.format(bm=32, wm=16, wn=32, bn=128, k=64, s=2, p=1)),
    (32, 18944, 3584, T.format(bm=32, wm=16, wn=32, bn=128, k=64, s=2, p=1)),
    (64, 11008, 4096, T.format(bm=64, wm=32, wn=64, bn=128, k=64, s=1, p=1)),
    (64, 4096, 4096, T.format(bm=64, wm=32, wn=64, bn=128, k=64, s=1, p=1)),
    (64, 3584, 37888, T.format(bm=64, wm=32, wn=64, bn=128, k=64, s=1, p=1)),
    (128, 4096, 4096, T.format(bm=64, wm=32, wn=64, bn=128, k=64, s=1, p=1)),
    (256, 4096, 11008, ""),
    (1024, 4096, 4096, "block-tile-k=32 smem-stages=3"),
]


def main():
    out, results = HERE / "builds", []
    pick = [int(v) for v in sys.argv[1:]] or range(len(CASES))
    for i in pick:
        M, K, N, opts = CASES[i]
        k_old = e2e.W4A16GemmF16.build(M, K, N, 128, bias=False, pipeline_opts=opts, workdir=out / f"old{i}", chip="sm_89")
        lib, count, report = swap.rebuild(k_old.compiled.lowered_mlir, out / f"new{i}", e2e)
        k_new = e2e.W4A16GemmF16(k_old.M, K, N, e2e.Compiled(lib, out / f"new{i}" / "lowered.mlir", {}), False)
        regs = [ln.split("Used")[1].split(",")[0].strip() for ln in report.split("\n") if "Used" in ln]
        layer = dp.Layer(K, N) if N >= 512 else None
        x = torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1
        layer.acts[M] = x
        packed_new = swap.permute(layer.packed)
        y_old = torch.empty(M, N, device="cuda", dtype=torch.half)
        y_new = torch.empty(M, N, device="cuda", dtype=torch.half)
        f_old = lambda: k_old.launch(x, layer.packed, layer.scale, layer.zp, None, y_old)  # noqa: E731
        f_new = lambda: k_new.launch(x, packed_new, layer.scale, layer.zp, None, y_new)  # noqa: E731
        f_old()
        f_new()
        torch.cuda.synchronize()
        ref = x.float() @ layer.dense
        err = [((y.float() - ref).abs().max() / ref.abs().max()).item() for y in (y_old, y_new)]
        same = bool(torch.equal(y_old, y_new))
        head = f"{M:5d} x {K:5d} x {N:5d}: {count:3d} pairs, regs {'/'.join(regs)}, err old {err[0]:.1e} new {err[1]:.1e}, bit-identical {same}"
        if count == 0 or max(err) > 0.01:
            print(head + "   << NOT MEASURED", flush=True)
            continue
        graphs = {"old": graph_of(f_old), "new": graph_of(f_new), "Marlin": graph_of(lambda: layer.marlin(x))}
        best = {n: float("inf") for n in graphs}
        for r in range(5):
            warm()
            for n in list(graphs) if r % 2 == 0 else list(graphs)[::-1]:
                best[n] = min(best[n], replay_time(graphs[n], x))
        print(head + f"\n      old {best['old']:8.1f}  new {best['new']:8.1f}  ({best['old'] / best['new']:.3f}x)   Marlin {best['Marlin']:8.1f}  "
              f"(old {best['Marlin'] / best['old']:.2f}, new {best['Marlin'] / best['new']:.2f})", flush=True)
        results.append({"M": M, "K": K, "N": N, "opts": opts, "us": best, "pairs": count, "bit_identical": same})
        (HERE / ("measure.json" if len(sys.argv) < 2 else "measure_part.json")).write_text(json.dumps(results, indent=1))
        del layer, graphs
        torch.cuda.empty_cache()
    r = [v["us"]["old"] / v["us"]["new"] for v in results]
    if r:
        import math

        print(f"\n{len(r)} kernels: geomean old/new {math.exp(sum(map(math.log, r)) / len(r)):.3f}x, worst {min(r):.3f}x, best {max(r):.3f}x")


if __name__ == "__main__":
    main()
