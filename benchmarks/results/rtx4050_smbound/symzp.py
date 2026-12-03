"""Experiment, no library change: the same decode kernel with the zero-point operand of qf.dequant replaced in the IR by the constant 8 (symmetric
GPTQ: every zero point is 8). Weights warm (L2-resident) and cold; every kernel is checked against a dense reference."""
import os, re, sys, warnings
warnings.filterwarnings("ignore")
os.environ["QUANTFORGE_NO_KERNEL_CACHE"] = "1"
ROOT = "/home/nguyen_quoc_hieu/QuantForge"
sys.path[:0] = [ROOT + "/python", ROOT + "/benchmarks", os.path.dirname(os.path.abspath(__file__))]
import torch
from quantforge import e2e
import decode_probe as dp
from compare_marlin_ops import graph_of, replay_time, warm
from repro import warm_time

CONST_ZP = [False]
real = e2e._compile_ir_uncached
REPLACED = []
def patched(ir, workdir, chip, opts):
    if CONST_ZP[0]:
        m = re.search(r"(\n[^\n]*%wf = qf\.dequant \S+ %scale, )%zp( [^:]*: tensor<[^>]+>, tensor<[^>]+>, )(tensor<[^>]+>)", ir)
        assert m, ir
        ir = ir[:m.start()] + "\n  %zc = arith.constant dense<8> : tensor<i8>" + m[1] + "%zc" + m[2] + "tensor<i8>" + ir[m.end():]
        REPLACED.append(ir)
    return real(ir, workdir, chip, opts)
e2e._compile_ir_uncached = patched

shapes = [tuple(map(int, s.split("x"))) for s in sys.argv[1:]]
for K, N in shapes:
    layer = dp.Layer(K, N)
    assert int(layer.zp.min()) == int(layer.zp.max()) == 8
    x = torch.nn.functional.pad(layer.acts[1], (0, 0, 0, 15))
    ref = x.float() @ layer.dense
    runs, keep = {}, []
    for name, const, bn, bk in [("today  bn64", False, 64, 128), ("zp=8   bn64", True, 64, 128)]:
        CONST_ZP[0] = const
        S = 4
        k = e2e.W4A16GemmAtomic.build(16, K, N, 128, S, pipeline_opts=f"decode=true block-tile-n={bn} warp-tile-n=16 block-tile-k={bk} smem-stages=1 prefetch-distance=1")
        out = torch.zeros(16, N, device="cuda", dtype=torch.float32)
        k.launch(x, layer.packed, layer.scale, layer.zp, out); torch.cuda.synchronize()
        err = ((out - ref).abs().max() / ref.abs().max()).item()
        assert err < 0.01, (name, err)
        def fn(k=k, out=out): k.launch(x, layer.packed, layer.scale, layer.zp, out)
        runs[name] = fn; keep.append((k, out, err))
    gs = {n: graph_of(f) for n, f in runs.items()}
    gs["marlin(1 row)"] = graph_of(lambda: layer.marlin(layer.acts[1]))
    cold, hot = {n: [] for n in gs}, {n: [] for n in gs}
    for r in range(4):
        warm(0.5)
        replay_time(next(iter(gs.values())), x)
        for n in list(gs)[:: 1 if r % 2 == 0 else -1]:
            cold[n].append(replay_time(gs[n], x)); hot[n].append(warm_time(gs[n]))
    MB = K * N / 2 / 1e6
    print(f"== {K}x{N} ({MB:.1f} MB), split 4, kernel alone; max rel. error " + ", ".join(f"{e:.4f}" for _, _, e in keep))
    for n in gs:
        print(f"   {n:14s} warm {min(hot[n]):6.1f} us [{min(hot[n]):.1f}..{max(hot[n]):.1f}] {MB/min(hot[n])*1e3:4.0f} GB/s | cold {min(cold[n]):6.1f} us [{min(cold[n]):.1f}..{max(cold[n]):.1f}]")
print("IR replaced", len(REPLACED), "times;", [l for l in REPLACED[0].splitlines() if "dequant" in l or "arith.constant dense" in l])
