"""A/B of the INT8 planner through the W4A8 op (compact layout, as the plugin's online W4A8): old = best sample, cold activations; new = median, hot.
Each side plans into its own empty cache."""
import json
import math
import os
import shutil
import sys
import tempfile
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, "python")
sys.path.insert(0, "benchmarks")
import torch  # noqa: E402

from compare_marlin_ops import graph_of, replay_time, warm  # noqa: E402
from quantforge import int8_plan, kfold, quant, torch_ops, w4a8_op  # noqa: E402,F401
from quantforge.e2e import W4A8GemmDq  # noqa: E402

ROWS = (32, 64, 96, 128, 192, 256)
SIDES = {"old": {"QUANTFORGE_PLAN_STAT": "min"}, "new": {}}
BUILT = []
_real = W4A8GemmDq.build.__func__


def _spy(cls, *a, **kw):
    k = _real(cls, *a, **kw)
    BUILT.append(kw.get("pipeline_opts", ""))
    return k


def use(side, tmp):
    os.environ.pop("QUANTFORGE_PLAN_STAT", None)
    os.environ.update(SIDES[side])
    os.environ["QUANTFORGE_TUNE_CACHE"] = os.path.join(tmp, f"tune_{side}.json")


def main():
    out_path, shapes = sys.argv[1], [tuple(map(int, s.split("x"))) for s in sys.argv[2:]]
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
    from vllm.model_executor.layers.quantization.utils.marlin_utils_test import marlin_quantize
    from vllm.scalar_type import scalar_types

    W4A8GemmDq.build = classmethod(_spy)
    tmp = tempfile.mkdtemp(prefix="qf_ab_int8_")
    results, same_cells = [], 0
    for K, N in shapes:
        for s in SIDES:
            use(s, tmp)
            int8_plan.preplan(K, N, rows=ROWS)
        torch.manual_seed(0)
        w = torch.randn(K, N, device="cuda", dtype=torch.float16) / 4
        _, mq, ms, _, _, _ = marlin_quantize(w, scalar_types.uint4b8, 128, False)
        ws = marlin_make_workspace_new(w.device)
        p8, gs, zp8, sw = quant.w4a8_quantize(w.t().float() * 0.5)
        e = kfold.no_fold(torch.device("cuda"))
        scale_nk = (gs.float() * sw.float()[:, None]).half()
        gs_k, zp_k = quant.kmajor_scales(gs), quant.kmajor_scales(zp8)
        print(f"== K={K} N={N}", flush=True)
        for M in ROWS:
            x = torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1
            run = lambda: torch.ops.quantforge.w4a8_hybrid(x, p8, gs, zp8, sw.float(), None, e[0], gs_k, zp_k, e[0], e[1], e[2], 128, scale_nk)  # noqa: E731
            marlin = lambda: ops.marlin_gemm(x, None, mq, None, ms, None, None, None, None, None, ws, scalar_types.uint4b8, M, N, K,  # noqa: E731
                                             is_k_full=True, use_atomic_add=False, use_fp32_reduce=True)
            graphs, launched, outs = {}, {}, {}
            for s in SIDES:
                use(s, tmp)
                w4a8_op._KERNELS.clear()
                BUILT.clear()
                outs[s] = run().clone()
                graphs[s] = graph_of(run)
                launched[s] = sorted(set(BUILT))
            if not torch.equal(outs["old"], outs["new"]):
                diff = (outs["old"].float() - outs["new"].float()).abs().max().item() / outs["old"].float().abs().max().item()
                if diff > 1e-3:
                    raise SystemExit(f"DIFFERENT RESULTS rows={M} K={K} N={N}: {diff:.3e}")
            if launched["old"] == launched["new"] or not launched["old"]:
                same_cells += 1
                print(f"   rows {M:3d}: same kernel", flush=True)
                continue
            graphs["Marlin"] = graph_of(marlin)
            best = {n: float("inf") for n in graphs}
            for r in range(5):
                warm()
                for n in list(graphs) if r % 2 == 0 else list(graphs)[::-1]:
                    best[n] = min(best[n], replay_time(graphs[n], x))
            short = lambda v: "; ".join(o.replace("block-tile-", "b").replace("warp-tile-", "w").replace(" thread-tile-k=32 smem-pad=16 accumulate=false", "") for o in v)  # noqa: E731
            print(f"   rows {M:3d}:  old {best['old']:7.1f}  new {best['new']:7.1f}  new/old speed {best['old'] / best['new']:.3f}x   Marlin {best['Marlin']:7.1f} "
                  f"(old {best['Marlin'] / best['old']:.2f}, new {best['Marlin'] / best['new']:.2f})   identical output {torch.equal(outs['old'], outs['new'])}\n"
                  f"        old: {short(launched['old'])}\n        new: {short(launched['new'])}", flush=True)
            results.append({"K": K, "N": N, "rows": M, "us": best, "launched": launched})
            json.dump(results, open(out_path, "w"), indent=1)
    r = [v["us"]["old"] / v["us"]["new"] for v in results]
    if r:
        gm = math.exp(sum(map(math.log, r)) / len(r))
        allc = math.exp(sum(map(math.log, r)) / (len(r) + same_cells))
        print(f"\n{len(r)} cells with another kernel (+{same_cells} same): geomean new/old speed {gm:.3f}x ({allc:.3f}x over all cells), median {sorted(r)[len(r) // 2]:.3f}x, "
              f"worst {min(r):.3f}x, best {max(r):.3f}x, {sum(v > 1.02 for v in r)} faster and {sum(v < 0.98 for v in r)} slower by more than 2 %")
    shutil.rmtree(tmp, ignore_errors=True)
    print("DONE")


if __name__ == "__main__":
    main()
