# Compiler options never screened for the 16..128-row W4A16 kernels: each on top of the planned tile, checked for correctness, timed in CUDA graphs next to Marlin.
import json, math, os, sys, tempfile, warnings
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "python"); sys.path.insert(0, "benchmarks")
from quantforge import atomic_plan, tile_plan, torch_ops
from quantforge.e2e import W4A16GemmF16
from compare_marlin_ops import graph_of, replay_time, warm
import decode_probe as dp

os.environ["QUANTFORGE_TUNE_CACHE"] = tempfile.mktemp(suffix=".json")
SINK = "sink-dequant-stores=true"
VARIANTS = {
    "sink 1/1": (None, 1, 1, SINK), "sink 2/0": (None, 2, 0, SINK), "sink 2/1": (None, 2, 1, SINK), "sink 3/2": (None, 3, 2, SINK), "sink 1/0": (None, 1, 0, SINK),
    "pad0": (None, None, None, "smem-pad=0"), "pad16": (None, None, None, "smem-pad=16"),
    "swizzle2": (None, None, None, "block-swizzle=2"), "swizzle4": (None, None, None, "block-swizzle=4"),
    "idx32": (None, None, None, "index-bitwidth=32 bare-kernel-pointers=true"),
    "opt2": (None, None, None, "opt-level=2"), "no-regtile": (None, None, None, "register-tile=false"),
    "pd2": (None, 1, 2, ""), "pd3": (None, 1, 3, ""),
}
CASES = [(16, 3584, 3584), (16, 3584, 37888), (32, 3584, 3584), (32, 3584, 37888), (32, 18944, 3584), (64, 3584, 3584), (64, 4096, 4096), (64, 11008, 4096),
         (64, 2048, 22016), (128, 4096, 4096)]
out, results = sys.argv[1], []
for M, K, N in CASES:
    layer = dp.Layer(K, N)
    layer.acts[M] = x = torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1
    atomic_plan.preplan(K, N, 128)
    tile_plan.plan_tile(M, K, N); tile_plan.plan_pipeline(M, K, N)
    base_opts = torch_ops.default_opts(M, K, N)
    if "block-tile" not in base_opts:
        base_opts = torch_ops._default_skinny(M, K, N) or "block-tile-m=64 warp-tile-m=32 warp-tile-n=64 block-tile-n=128 block-tile-k=64 smem-stages=1 prefetch-distance=1"
    ref = x.float() @ layer.dense
    y = torch.empty(M, N, device="cuda", dtype=torch.half)

    def run_of(opts):
        try:
            k = W4A16GemmF16.build(M, K, N, 128, bias=False, pipeline_opts=opts)
        except Exception as e:  # noqa: BLE001
            return f"build: {str(e).splitlines()[0][:100]}"
        if k.M != M:
            return "padded"
        f = lambda k=k: k.launch(x, layer.packed, layer.scale, layer.zp, None, y)
        for _ in range(2):
            y.zero_(); f(); torch.cuda.synchronize()
            err = ((y.float() - ref).abs().max() / ref.abs().max()).item()
            if err > 0.01:
                return f"WRONG {err:.3f}"
        return (f, k)

    runs, bad = {"planned": run_of(base_opts)}, {}
    for name, (_, st, pd, extra) in VARIANTS.items():
        o = base_opts
        if st is not None:
            o = tile_plan.with_pipe(o, st, pd)
        r = run_of(f"{o} {extra}".strip())
        if isinstance(r, str):
            bad[name] = r
        else:
            runs[name] = r
    # screening in graphs (what a model sees), then the best four against the planned kernel again over more rounds
    graphs = {n: graph_of(r[0]) for n, r in runs.items()}
    first = {n: float("inf") for n in graphs}
    warm()
    for r in range(2):
        for n in list(graphs) if r == 0 else list(graphs)[::-1]:
            first[n] = min(first[n], replay_time(graphs[n], x, 20))
    top = ["planned"] + sorted((n for n in graphs if n != "planned"), key=first.get)[:4]
    mg = graph_of(lambda: layer.marlin(x))
    best = {n: float("inf") for n in top}; mar = float("inf")
    for r in range(5):
        warm()
        mar = min(mar, replay_time(mg, x))
        for n in top if r % 2 == 0 else top[::-1]:
            best[n] = min(best[n], replay_time(graphs[n], x))
    base = best["planned"]
    w = min(top[1:], key=best.get)
    short = base_opts.replace("block-tile-", "b").replace("warp-tile-", "w").replace("smem-stages=", "st").replace("prefetch-distance=", "pd")
    print(f"== {M} x {K} x {N}: Marlin {mar:.1f}  planned {base:.1f} ({mar / base:.2f} of Marlin)  [{short}]", flush=True)
    print("   " + "  ".join(f"{n} {base / best[n]:.3f}x" for n in sorted(top[1:], key=best.get)), flush=True)
    if bad:
        print("   not counted: " + "; ".join(f"{n}: {v}" for n, v in bad.items())[:400], flush=True)
    results.append({"M": M, "K": K, "N": N, "base_opts": base_opts, "marlin": mar, "planned": base, "screen": first, "final": best, "bad": bad, "winner": w})
    json.dump(results, open(out, "w"), indent=1)
    del layer, graphs, runs
    torch.cuda.empty_cache()
print("DONE")
