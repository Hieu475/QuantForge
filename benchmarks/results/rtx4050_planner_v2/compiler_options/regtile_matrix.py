# which output modes are wrong when the accumulators do not stay in registers? (compile error = good: loud; WRONG = silent miscompile)
import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "python")
import torch
from quantforge import e2e
from quantforge.e2e import W4A16Gemm, W4A16GemmF16, W4A16GemmAtomic, pack_int4, dequant_reference

M, K, N, G = 128, 256, 256, 128
g = torch.Generator(device="cuda").manual_seed(0)
x = (torch.rand(M, K, device="cuda", generator=g) * 2 - 1).half()
q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
s = (torch.rand(K // G, N, device="cuda", generator=g) * 0.02 + 0.002).half()
z = torch.randint(6, 10, (K // G, N), device="cuda", dtype=torch.int8, generator=g)
w = pack_int4(q)
ref = x.float() @ dequant_reference(q, s, z).float()
sw = lambda r: torch.nn.functional.silu(r[:, 0::2]) * r[:, 1::2]  # noqa: E731
act = {"none": lambda r: r, "relu": torch.relu, "silu": torch.nn.functional.silu, "gelu": lambda r: torch.nn.functional.gelu(r, approximate="tanh")}

def judge(got, want):
    err = ((got.float() - want).abs().max() / want.abs().max()).item()
    return "ok" if err < 2e-3 else f"WRONG ({err:.2f})"

def mode(name, opts):
    try:
        if name in act:                          # f32 accumulate, optional activation (C starts at a non-zero value)
            k = W4A16Gemm.build(M, K, N, group_size=G, pipeline_opts=opts, epilogue=name)
            c0 = torch.full((M, N), 0.25, device="cuda", dtype=torch.float32)
            return judge(k.run(x, w, s, z, out=c0.clone()), act[name](ref + 0.25))
        if name == "overwrite":                  # accumulate=false: C = A @ W into a dirty buffer
            k = W4A16Gemm.build(M, K, N, group_size=G, pipeline_opts=opts, accumulate=False)
            c = torch.full((M, N), 7.0, device="cuda", dtype=torch.float32)
            return judge(k.run(x, w, s, z, out=c), ref)
        if name == "swiglu":
            k = W4A16Gemm.build(M, K, N, group_size=G, pipeline_opts=opts, epilogue="swiglu")
            c = torch.full((M, N // 2), 7.0, device="cuda", dtype=torch.float32)
            return judge(k.run(x, w, s, z, out=c), sw(ref))
        if name == "f16-store":
            k = W4A16GemmF16.build(M, K, N, G, bias=False, pipeline_opts=opts)
            y = torch.full((M, N), 7.0, device="cuda", dtype=torch.half)
            k.launch(x, w, s, z, None, y); torch.cuda.synchronize()
            return judge(y, ref)
        if name == "atomic-add":
            k = W4A16GemmAtomic.build(16, K, N, G, 2, pipeline_opts="decode=true block-tile-n=64 warp-tile-n=16 block-tile-k=64 smem-stages=1 " + opts)
            y = torch.zeros(16, N, device="cuda", dtype=torch.float32)
            k.launch(x[:16].contiguous(), w, s, z, y); torch.cuda.synchronize()
            return judge(y, ref[:16])
    except Exception as e:  # noqa: BLE001
        return "compile error" if "command failed" in str(e) else f"{type(e).__name__}: {str(e).splitlines()[0][:80]}"

MODES = ["none", "relu", "silu", "gelu", "overwrite", "swiglu", "f16-store", "atomic-add"]
print(f"{'mode':11s}" + "".join(f"{o or '(default)':>26s}" for o in sys.argv[1:]))
for m in MODES:
    print(f"{m:11s}" + "".join(f"{mode(m, o):>26s}" for o in sys.argv[1:]), flush=True)
