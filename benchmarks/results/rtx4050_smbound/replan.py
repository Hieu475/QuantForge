"""Plan the given layer shapes from an empty cache with the compiler in QUANTFORGE_BUILD_DIR, as the vLLM plugin does when it loads weights."""
import sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python")
from quantforge import atomic_plan, autotune as at, torch_ops  # noqa: F401
t0 = time.time()
for kn in sys.argv[1:]:
    K, N = map(int, kn.split("x"))
    atomic_plan.preplan(K, N, 128)
    print(f"  planned {kn} ({time.time() - t0:.0f} s)", flush=True)
