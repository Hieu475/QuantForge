"""One kernel alone, general against zp8, over schedules that put different numbers of blocks on each SM (plain f16-store and split-K), weights warm."""
import os, sys, statistics, warnings
warnings.filterwarnings("ignore")
ROOT = "/home/nguyen_quoc_hieu/QuantForge"
sys.path[:0] = [ROOT + "/python", ROOT + "/benchmarks", os.path.dirname(os.path.abspath(__file__))]
import torch
from quantforge.e2e import W4A16GemmAtomic, W4A16GemmF16, pack_int4, dequant_reference
from compare_marlin_ops import graph_of, warm
from repro import warm_time

G = 128
SMS = torch.cuda.get_device_properties(0).multi_processor_count
def opts(rows, bn, bk):
    if rows == 16:
        return f"decode=true block-tile-n={bn} warp-tile-n=16 block-tile-k={bk} smem-stages=1 prefetch-distance=1"
    return f"block-tile-m={rows} warp-tile-m=32 warp-tile-n={16 if bn <= 64 else 32} block-tile-n={bn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"

for spec in sys.argv[1:]:
    rows, K, N, S, bn, bk = map(int, spec.split(","))
    g = torch.Generator(device="cuda").manual_seed(1)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    packed = pack_int4(q); scale = (torch.rand(K // G, N, device="cuda", generator=g) * .02 + .002).half()
    zero = torch.full((K // G, N), 8, dtype=torch.int8, device="cuda")
    x = (torch.rand(rows, K, device="cuda", generator=g) * 2 - 1).half()
    ref = x.float() @ dequant_reference(q, scale, zero).float()
    graphs, keep = {"A": [], "B": []}, []
    try:
        for i in range(3):
            for s in ("AB" if i % 2 == 0 else "BA"):
                if S > 1:
                    k = W4A16GemmAtomic.build(rows, K, N, G, S, pipeline_opts=opts(rows, bn, bk), zp8=s == "B")
                    out = torch.zeros(rows, N, device="cuda", dtype=torch.float32)
                    fn = lambda k=k, out=out: k.launch(x, packed, scale, zero, out)
                else:
                    k = W4A16GemmF16.build(rows, K, N, G, pipeline_opts=opts(rows, bn, bk), zp8=s == "B")
                    out = torch.empty(rows, N, device="cuda", dtype=torch.float16)
                    fn = lambda k=k, out=out: k.launch(x, packed, scale, zero, None, out)
                if S > 1: out.zero_()
                fn(); torch.cuda.synchronize()
                assert ((out.float() - ref).abs().max() / ref.abs().max()).item() < 0.01, spec
                graphs[s].append(graph_of(fn)); keep.append((k, out, fn))
    except Exception as e:
        print(spec, "not built:", type(e).__name__, str(e).splitlines()[0][:100]); continue
    times = {(s, i): [] for s in "AB" for i in range(3)}
    order = [(s, i) for i in range(3) for s in ("AB" if i % 2 == 0 else "BA")]
    for rnd in range(3):
        warm(0.5); warm_time(graphs["A"][0], 30)
        for s, i in order if rnd % 2 == 0 else order[::-1]:
            times[s, i].append(warm_time(graphs[s][i], 30))
    per = {s: [statistics.median(times[s, i]) for i in range(3)] for s in "AB"}
    a, b = statistics.median(per["A"]), statistics.median(per["B"])
    verdict = "faster" if max(per["B"]) < min(per["A"]) else "slower" if min(per["B"]) > max(per["A"]) else "overlap"
    blocks = N // bn * S
    MB = K * N / 2 / 1e6
    print(f"rows={rows:3d} {K:6d}x{N:5d} split={S} bn={bn:3d} bk={bk:3d} blocks={blocks:4d} ({blocks/SMS:4.1f}/SM) {MB:5.1f}MB  general {a:7.1f} ({MB/a*1e3:4.0f} GB/s)  zp8 {b:7.1f}  speedup {a/b:.3f}x {verdict}", flush=True)
print("DONE grid_zp8")
