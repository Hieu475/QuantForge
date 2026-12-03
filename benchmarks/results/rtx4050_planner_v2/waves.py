# one fixed 64-row kernel against Marlin over output widths: is the gap a matter of how the column blocks fall on the 20 SMs?
import sys, warnings, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "python"); sys.path.insert(0, "benchmarks")
from quantforge.e2e import W4A16GemmF16, W4A16Gemm, pack_int4
from compare_marlin_ops import graph_of, replay_time, warm
import decode_probe as dp
M = 64
OPTS = "block-tile-m=64 warp-tile-m=32 warp-tile-n=32 block-tile-n=128 block-tile-k=64 smem-stages=1 prefetch-distance=1"
for K in (11008, 4096):
    print(f"== 64 rows, K={K}: blocks of 128 columns on 20 SMs     (us; ns per column; Marlin/ours)")
    for blocks in (20, 24, 30, 32, 36, 40, 48, 60, 64, 80):
        N = blocks * 128
        layer = dp.Layer(K, N)
        x = torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1
        k = W4A16GemmF16.build(M, K, N, 128, bias=False, pipeline_opts=OPTS)
        y = torch.empty(M, N, device="cuda", dtype=torch.half)
        ours = graph_of(lambda: k.launch(x, layer.packed, layer.scale, layer.zp, None, y))
        mar = graph_of(lambda: layer.marlin(x))
        a = b = 1e9
        for r in range(3):
            warm(0.4)
            for which in (0, 1) if r % 2 == 0 else (1, 0):
                if which == 0: a = min(a, replay_time(ours, x))
                else: b = min(b, replay_time(mar, x))
        print(f"   {blocks:3d} blocks (N={N:5d}): ours {a:7.1f}  Marlin {b:7.1f}   per column ours {a/N*1000:6.1f} Marlin {b/N*1000:6.1f}   ratio {b/a:.2f}", flush=True)
        del layer, ours, mar
        torch.cuda.empty_cache()
