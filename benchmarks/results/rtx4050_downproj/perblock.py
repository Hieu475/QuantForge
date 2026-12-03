"""Rate at which ONE block of a 16-row W4A16 kernel streams weights, with fewer blocks than SMs (so DRAM is far from its limit).
Slope between two K sizes (removes launch overhead). usage: perblock.py [variant ...]"""
import sys, torch
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python"); sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/benchmarks")
import ptxfence  # noqa: F401
from quantforge.e2e import W4A16GemmF16, pack_int4
from compare_marlin_ops import warm
from quantforge import autotune as at
import os; HOT = os.environ.get("HOT") == "1"
G = 128; K1, K2 = 9216, 18944
variants = sys.argv[1:] or [f"{bn}:{wn}:{bk}:{s}:{p}" for bn, wn in ((64, 16), (128, 16)) for bk in (64, 128) for s, p in ((1, 1), (3, 2))]
warm()
print("variant bn:wn:bk:stages:pd | blocks -> GB/s per block (weights + scales)")
for v in variants:
    bn, wn, bk, st, pd, un = (int(a) for a in (v + ":0").split(":")[:6])
    opts = f"decode=true block-tile-n={bn} warp-tile-n={wn} block-tile-k={bk} smem-stages={st} prefetch-distance={pd}" + (" prefetch-unroll=true" if un else "")
    row = []
    for blocks in (1, 4, 8, 16):
        N = bn * blocks; t = {}
        try:
            for K in (K1, K2):
                g = torch.Generator(device="cuda").manual_seed(0)
                q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
                packed = pack_int4(q); scale = (torch.rand(K // G, N, device="cuda", generator=g) * .02 + .002).half()
                zp = torch.full((K // G, N), 8, dtype=torch.int8, device="cuda")
                x = torch.randn(16, K, device="cuda", generator=g).half(); y = torch.empty(16, N, device="cuda", dtype=torch.half)
                k = W4A16GemmF16.build(16, K, N, G, bias=False, pipeline_opts=opts)
                run = lambda: k.launch(x, packed, scale, zp, None, y)

                t[K] = at.event_time(run, iters=15, repeats=2, flush=not HOT, hot=(x,), stat="median") * 1e6
            bytes_ = (K2 - K1) * bn * (0.5 + 3 / G)
            row.append(f"{blocks:2d}: {bytes_ / (t[K2] - t[K1]) / 1e3:5.2f} ({t[K2]:6.1f} us)")
        except Exception as e:
            row.append(f"{blocks:2d}: {type(e).__name__} {(str(e).splitlines() or [""])[0][:80]}")
    print(f"{v:16s} " + " | ".join(row), flush=True)
