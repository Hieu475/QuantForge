"""One cold launch of a 16-row kernel with 4 blocks, for ncu (ncu flushes the caches before the launch unless --cache-control none)."""
import sys, torch
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python")
from quantforge.e2e import W4A16GemmF16, pack_int4
bn, bk, blocks, K = (int(a) for a in sys.argv[1:5]); N, G = bn * blocks, 128
opts = f"decode=true block-tile-n={bn} warp-tile-n=16 block-tile-k={bk} smem-stages=1 prefetch-distance=1"
q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8)
scale = (torch.rand(K // G, N, device="cuda") * .02 + .002).half(); zp = torch.full((K // G, N), 8, dtype=torch.int8, device="cuda")
x = torch.randn(16, K, device="cuda").half(); y = torch.empty(16, N, device="cuda", dtype=torch.half); packed = pack_int4(q)
k = W4A16GemmF16.build(16, K, N, G, bias=False, pipeline_opts=opts)
k.launch(x, packed, scale, zp, None, y); torch.cuda.synchronize()
