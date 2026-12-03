"""For ncu --cache-control none: the same 1-row decode launched several times, so that the profiled launch finds the weights in L2."""
import os, sys, warnings
warnings.filterwarnings("ignore")
ROOT = "/home/nguyen_quoc_hieu/QuantForge"
sys.path[:0] = [ROOT + "/python", ROOT + "/benchmarks"]
import torch
import decode_probe as dp
from quantforge.e2e import W4A16GemmAtomic

which, K, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
layer = dp.Layer(K, N)
if which == "marlin":
    act = layer.acts[1]
    for _ in range(8):
        layer.marlin(act)
else:
    S, bn, wn, bk = (int(a) for a in sys.argv[4:8])
    opts = f"decode=true block-tile-n={bn} warp-tile-n={wn} block-tile-k={bk} smem-stages=1 prefetch-distance=1"
    k = W4A16GemmAtomic.build(16, K, N, 128, S, pipeline_opts=opts)
    x = torch.nn.functional.pad(layer.acts[1], (0, 0, 0, 15))
    out = torch.zeros(16, N, device="cuda", dtype=torch.float32)
    for _ in range(8):
        k.launch(x, layer.packed, layer.scale, layer.zp, out)
torch.cuda.synchronize()
