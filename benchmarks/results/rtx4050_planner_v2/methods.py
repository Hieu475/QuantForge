# the same kernels timed three ways: the planner's (event_time: L2 flushed, activations cold too), a CUDA graph with cold weights and hot activations
# (the A/B and compare_marlin_ops), and the planner's way with the activations touched after the flush
import sys, warnings, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "python"); sys.path.insert(0, "benchmarks")
from quantforge import autotune as at
from quantforge.e2e import W4A16GemmF16, pack_int4
from compare_marlin_ops import graph_of, replay_time, warm
dev = "cuda"
def D(bk, st, pd): return f"decode=true block-tile-n=128 warp-tile-n=16 block-tile-k={bk} smem-stages={st} prefetch-distance={pd}"
def T(m, wm, wn, bn, bk, st, pd): return f"block-tile-m={m} warp-tile-m={wm} warp-tile-n={wn} block-tile-n={bn} block-tile-k={bk} smem-stages={st} prefetch-distance={pd}"
cases = [
 (16, 3584, 37888, {"bk128 1/1": D(128,1,1), "bk64 3/2": D(64,3,2), "bk32 1/1": D(32,1,1)}),
 (64, 4096, 4096, {"128n 1/1": T(64,32,64,128,64,1,1), "128n 3/2": T(64,32,64,128,64,3,2)}),
 (32, 3584, 4608, {"wn16 1/1": T(32,32,16,128,64,1,1), "wn32 2/1": T(32,16,32,128,64,2,1)}),
]
for rows, K, N, opts in cases:
    g = torch.Generator(device=dev).manual_seed(0)
    x = (torch.rand(rows, K, device=dev, generator=g) * 2 - 1).half()
    packed = pack_int4(torch.randint(0, 16, (K, N), device=dev, dtype=torch.int8, generator=g))
    scale = (torch.rand(K // 128, N, device=dev, generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device=dev, dtype=torch.int8, generator=g)
    y = torch.empty(rows, N, device=dev, dtype=torch.half)
    runs = {}
    for n, o in opts.items():
        k = W4A16GemmF16.build(rows, K, N, 128, bias=False, pipeline_opts=o)
        runs[n] = (lambda k=k: k.launch(x, packed, scale, zero, None, y))
    graphs = {n: graph_of(f) for n, f in runs.items()}
    res = {m: {n: 1e9 for n in runs} for m in ("event", "event+hot act", "graph")}
    for r in range(5):
        order = list(runs) if r % 2 == 0 else list(runs)[::-1]
        warm(0.5)
        for n in order:
            res["event"][n] = min(res["event"][n], at.event_time(runs[n]) * 1e6)
        real = at._flush_l2
        at._flush_l2 = lambda *a, _r=real: (_r(*a), x.max())
        for n in order:
            res["event+hot act"][n] = min(res["event+hot act"][n], at.event_time(runs[n]) * 1e6)
        at._flush_l2 = real
        for n in order:
            res["graph"][n] = min(res["graph"][n], replay_time(graphs[n], x))
    print(f"== {rows} x {K} x {N}")
    first = next(iter(runs))
    for m, d in res.items():
        print(f"   {m:14s}" + "  ".join(f"{n}: {t:7.1f} ({d[first]/t:.3f}x)" for n, t in d.items()))
