"""Warm (L2-resident) 1-row timings of forced 16-row schedules, through the op (decode_probe's forcing), next to Marlin."""
import os, sys, shutil, tempfile, itertools, warnings
warnings.filterwarnings("ignore")
ROOT = "/home/nguyen_quoc_hieu/QuantForge"
sys.path[:0] = [ROOT + "/python", ROOT + "/benchmarks", os.path.dirname(os.path.abspath(__file__))]
cache = os.path.join(tempfile.mkdtemp(), "tune.json")
shutil.copy(os.environ["QUANTFORGE_TUNE_CACHE"], cache)
os.environ["QUANTFORGE_TUNE_CACHE"] = cache
import torch
import decode_probe as dp
from quantforge import atomic_plan, torch_ops as qt
from compare_marlin_ops import graph_of, warm
from repro import warm_time

K, N = map(int, sys.argv[1].split("x"))
atomic_plan.preplan(K, N, 128)
force = dp.Forcer(cache)
atomic_plan.MIN_RATIO, atomic_plan.MAX_N, atomic_plan.MAX_N_SKINNY = 0.0, 1 << 30, 1 << 30
dp.W4A16GemmAtomic.build, dp.W4A16GemmF16.build = classmethod(dp._spy_atomic), classmethod(dp._spy_f16)
layer = dp.Layer(K, N)
act = layer.acts[1]
mg = graph_of(lambda: layer.marlin(act))
res = []
cands = [None] + dp.candidates(16, K, N, (2, 4, 8, 16, 37))
# other pipeline settings on a few base tiles
for base in [(64, 16, 128), (64, 16, 64), (32, 16, 128), (128, 16, 128)]:
    for pipe in dp.PIPES:
        for S in (2, 4, 8):
            if K % (S * 128) == 0 and N % base[0] == 0:
                cands.append((S, dp.opts_of(16, base).replace(dp.DEFAULT_PIPE, pipe)))
warm()
for c in cands:
    force(16, K, N, c)
    try:
        run = layer.op(1)
        err = layer.error(1, run())
        if c is not None and not dp.used(c): continue
        if err > 0.01: print("WRONG", dp.name(c), err); continue
        g = graph_of(run)
        res.append((warm_time(g, 30), dp.name(c)))
    except Exception as e:
        continue
warm()
m = warm_time(mg, 60)
res.sort()
MB = K * N / 2 / 1e6
print(f"{K}x{N} warm rows=1: Marlin {m:.1f} us ({MB/m*1e3:.0f} GB/s); {len(res)} schedules")
for t, n in res[:10]:
    print(f"  {t:7.1f} us {MB/t*1e3:5.0f} GB/s  Marlin/x {m/t:.2f}  {n}")
print("  today:", [f"{t:.1f}" for t, n in res if n == "today's plan"])
