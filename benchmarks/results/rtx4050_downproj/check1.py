import os, sys, torch
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python")
import ptxfence  # noqa: F401
from quantforge.e2e import W4A16GemmF16, pack_int4, dequant_reference
bn, bk, pd, blocks, K = (int(a) for a in sys.argv[1:6])
N, G = bn * blocks, 128
opts = f"decode=true block-tile-n={bn} warp-tile-n=16 block-tile-k={bk} smem-stages=1 prefetch-distance={pd} prefetch-unroll=true"
g = torch.Generator(device="cuda").manual_seed(0)
q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
scale = (torch.rand(K // G, N, device="cuda", generator=g) * .02 + .002).half(); zp = torch.randint(6, 10, (K // G, N), device="cuda", dtype=torch.int8, generator=g)
x = torch.randn(16, K, device="cuda", generator=g).half(); y = torch.empty(16, N, device="cuda", dtype=torch.half)
k = W4A16GemmF16.build(16, K, N, G, bias=False, pipeline_opts=opts)
k.launch(x, pack_int4(q), scale, zp, None, y); torch.cuda.synchronize()
ref = x.float() @ dequant_reference(q, scale, zp).float()
print(f"bn={bn} bk={bk} pd={pd} blocks={blocks} K={K} fence={os.environ.get('FENCE')}: rel err {((y.float()-ref).abs().max()/ref.abs().max()).item():.2e}")
