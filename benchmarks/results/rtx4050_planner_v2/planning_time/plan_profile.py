# where does the first planning of a layer shape go: compiling candidate kernels, or timing them on the GPU?
import os, sys, time, tempfile, collections, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "python")
os.environ["QUANTFORGE_TUNE_CACHE"] = tempfile.mktemp(suffix=".json")
os.environ["QUANTFORGE_NO_KERNEL_CACHE"] = "1"                # a first load: nothing compiled yet
import torch
from quantforge import atomic_plan, autotune as at, e2e, tile_plan
spent, calls = collections.Counter(), collections.Counter()
def timed(mod, name, label):
    real = getattr(mod, name)
    def w(*a, **k):
        t = time.time()
        try:
            return real(*a, **k)
        finally:
            spent[label] += time.time() - t; calls[label] += 1
    setattr(mod, name, w)
timed(e2e, "_compile_ir_uncached", "compile")
timed(e2e, "_run", "  of it: subprocesses")
timed(at, "event_time", "gpu timing")
timed(at, "device_time", "gpu timing (profiler, K-fold)")
torch.zeros(1, device="cuda")
for kn in sys.argv[1:]:
    K, N = map(int, kn.split("x"))
    spent.clear(); calls.clear(); t0 = time.time()
    atomic_plan.preplan(K, N, 128)
    total = time.time() - t0
    print(f"== {K} x {N}: preplan {total:.1f} s")
    for label in spent:
        print(f"   {label:32s} {spent[label]:6.1f} s  ({100 * spent[label] / total:3.0f} %)  {calls[label]} calls")
