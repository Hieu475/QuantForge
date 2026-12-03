"""The REAL split-K planner, deciding the same layer again and again (a fresh cache each time) with different GPU states injected right before it times.
For each trial: the ratio it decided on (best split / plain), and next to it the ratio of the same two kernels sampled alternately (A B B A ...)."""
import os, random, re, statistics, sys, tempfile, time, io, contextlib, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python")
import torch
from quantforge import atomic_plan, autotune as at, tile_plan, torch_ops as qt
SHAPES = [tuple(int(v) for v in a.split("x")) for a in sys.argv[1].split(",")]; ROWS = int(sys.argv[2]); TRIALS = int(sys.argv[3])
dense = torch.randn(2048, 2048, device="cuda", dtype=torch.half)
def state(kind):
    if kind == "idle": time.sleep(2.0)
    elif kind == "dense":
        end = time.time() + 0.5
        while time.time() < end: dense @ dense; torch.cuda.synchronize()
def paired(a, b, hot, n=40):
    ta, tb = [], []
    for f in (a, b): f()
    for i in range(n):
        for f, out in (((a, ta), (b, tb)) if i % 2 == 0 else ((b, tb), (a, ta))):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            at._flush_l2()
            for t in hot: t.max()
            e0.record(); f(); e1.record(); e1.synchronize(); out.append(e0.elapsed_time(e1) * 1e-3)
    return statistics.median(ta), statistics.median(tb)
real = tile_plan._time_two_passes
captured = {}
kind_now = ["none"]
def spy(runs, hot=()):
    state(kind_now[0])
    times = real(runs, hot)
    if len(runs) > 2:                               # the split-K comparison: runs[0] is the plain kernel
        best = min(range(1, len(runs)), key=lambda i: times[i])
        state(kind_now[0])
        pa, pb = paired(runs[0], runs[best], hot)
        captured.update(plain=times[0], best=times[best], which=best, pa=pa, pb=pb)
    return times
tile_plan._time_two_passes = spy
random.seed(1)
for K, N in SHAPES:
    res = []
    for t in range(TRIALS):
        kind_now[0] = ("none", "idle", "dense")[t % 3]
        os.environ["QUANTFORGE_TUNE_CACHE"] = os.path.join(tempfile.mkdtemp(), "tune.json"); qt.clear_cache(); captured.clear()
        atomic_plan.plan_atomic(K, N, 128, rows=ROWS)
        c = dict(captured)
        extra = atomic_plan.CONVERT_US * 1e-6
        seq = (c["best"] + extra) / c["plain"]; alt = (c["pb"] + extra) / c["pa"]
        res.append((seq, alt, c["plain"] * 1e6, c["pa"] * 1e6, kind_now[0], c["which"]))
        print(f"  {K}x{N} rows {ROWS} trial {t:2d} [{kind_now[0]:5s}] one-after-other: plain {c['plain']*1e6:6.1f}  ratio {seq:.3f}   alternating: plain {c['pa']*1e6:6.1f}  ratio {alt:.3f}   (split #{c['which']})", flush=True)
    for i, name, p in ((0, "one after the other (today)", 2), (1, "alternating samples", 3)):
        r = [x[i] for x in res]; v = [x[p] for x in res]
        print(f"{K}x{N} {name:28s}: ratio {min(r):.3f} .. {max(r):.3f} (spread {100*(max(r)/min(r)-1):4.1f} %, sd {statistics.pstdev(r):.4f})   plain kernel read {min(v):.1f} .. {max(v):.1f} us   taken at 0.88: {sum(x <= 0.88 for x in r)}/{len(r)}")
