# Wide screen of 64-row schedules (kernel level, the planner's median timing); the best ones and today's plan then in CUDA graphs next to Marlin.
import itertools, json, os, sys, tempfile, warnings
import torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "python"); sys.path.insert(0, "benchmarks")
from quantforge import atomic_plan, tile_plan, torch_ops
from quantforge.e2e import W4A16GemmF16, W4A16GemmAtomic, dequant_reference
from compare_marlin_ops import graph_of, replay_time, warm
import decode_probe as dp

M, G = 64, 128
os.environ["QUANTFORGE_TUNE_CACHE"] = tempfile.mktemp(suffix=".json")
out_rows = []
for kn in sys.argv[2:]:
    K, N = map(int, kn.split("x"))
    layer = dp.Layer(K, N)
    layer.acts[M] = x = torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1
    atomic_plan.preplan(K, N, G)
    planned = torch_ops.default_opts(M, K, N)
    ref = x.float() @ layer.dense
    y16 = torch.empty(2 * M, N, device="cuda", dtype=torch.half)

    def run_of(opts, S=0, bm=64):
        try:
            if S:
                k = W4A16GemmAtomic.build(M, K, N, G, S, pipeline_opts=opts)
                acc = torch.zeros(M, N, device="cuda", dtype=torch.float32)

                def f(k=k):
                    acc.zero_(); k.launch(x, layer.packed, layer.scale, layer.zp, acc); y16[:M].copy_(acc)
            else:
                k = W4A16GemmF16.build(M, K, N, G, bias=False, pipeline_opts=opts)
                f = lambda k=k: k.launch(x, layer.packed, layer.scale, layer.zp, None, y16[:M])
        except Exception:
            return None
        y16.zero_(); f(); torch.cuda.synchronize()
        err = ((y16[:M].float() - ref).abs().max() / ref.abs().max()).item()
        if err > 0.01:
            print(f"WRONG {S} {opts}: {err:.3f}", flush=True)
            return None
        return (f, k)

    def T(bm, bn, wm, wn, bk, st=1, pd=1):
        return f"block-tile-m={bm} warp-tile-m={wm} warp-tile-n={wn} block-tile-n={bn} block-tile-k={bk} smem-stages={st} prefetch-distance={pd}"

    base = run_of(planned)
    results = []
    warm()
    for bm, bn, wm, wn, bk in itertools.product((64, 32), (64, 128, 256), (16, 32, 64), (16, 32, 64, 128), (32, 64, 128)):
        if wm > bm or wn > bn or N % bn or K % bk:
            continue
        warps = (bm // wm) * (bn // wn)
        if warps not in (1, 2, 4, 8) or (bm == 32 and bn == 64):      # block threads 32..256; the narrow 32x64 block is a narrow-grid candidate already
            continue
        r = run_of(T(bm, bn, wm, wn, bk))
        if r is None:
            continue
        results.append((tile_plan.planner_time(r[0], (x,)) * 1e6, 0, T(bm, bn, wm, wn, bk), r))
    results.sort(key=lambda v: v[0])
    # other pipeline depths and split-K on the best tiles
    for t, _, opts, _ in results[:6]:
        for st, pd in tile_plan._PIPES[1:]:
            o = tile_plan.with_pipe(opts, st, pd)
            r = run_of(o)
            if r:
                results.append((tile_plan.planner_time(r[0], (x,)) * 1e6, 0, o, r))
        for S in (2, 4):
            if K % (S * G) == 0:
                r = run_of(opts, S)
                if r:
                    results.append((tile_plan.planner_time(r[0], (x,)) * 1e6, S, opts, r))
    results.sort(key=lambda v: v[0])
    top = results[:5]
    graphs = [graph_of(base[0])] + [graph_of(r[3][0]) for r in top]
    mg = graph_of(lambda: layer.marlin(x))
    best = [1e9] * len(graphs); mar = 1e9
    for rnd in range(5):
        warm()
        mar = min(mar, replay_time(mg, x))
        for i in range(len(graphs)) if rnd % 2 == 0 else range(len(graphs) - 1, -1, -1):
            best[i] = min(best[i], replay_time(graphs[i], x))
    short = lambda o: o.replace("block-tile-", "b").replace("warp-tile-", "w").replace("smem-stages=", "st").replace("prefetch-distance=", "pd")
    print(f"\n== 64 x {K} x {N}: {len(results)} schedules; Marlin {mar:.1f} us; today's kernel {best[0]:.1f} us ({mar/best[0]:.2f} of Marlin)  {short(planned)}")
    for (t, S, o, _), g in sorted(zip(top, best[1:]), key=lambda v: v[1]):
        print(f"   graph {g:7.1f} us ({best[0]/g:.3f}x of today, {mar/g:.2f} of Marlin)  screen {t:7.1f}  {'split %d ' % S if S else ''}{short(o)}", flush=True)
    out_rows.append({"K": K, "N": N, "marlin": mar, "today": best[0], "planned": planned,
                     "top": [{"S": S, "opts": o, "screen": t, "graph": g} for (t, S, o, _), g in zip(top, best[1:])],
                     "screen": [[v[0], v[1], v[2]] for v in results]})
    json.dump(out_rows, open(sys.argv[1], "w"))
    del layer, results, graphs
    torch.cuda.empty_cache()
print("DONE")
