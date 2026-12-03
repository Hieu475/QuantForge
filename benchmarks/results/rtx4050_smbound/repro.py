"""Is the kernel's limit inside the SM? 1-row decode, ours (today's plan, through the op) against Marlin, weights cold (L2 flushed before each call)
and warm (the same graph replayed first, weights that fit stay in L2: DRAM is out of the picture)."""
import os, sys, statistics, warnings
warnings.filterwarnings("ignore")
ROOT = "/home/nguyen_quoc_hieu/QuantForge"
sys.path[:0] = [ROOT + "/python", ROOT + "/benchmarks"]
import torch
from compare_marlin_ops import build, graph_of, replay_time, warm

def warm_time(g, n=60):
    ts = []
    for _ in range(n):
        for _ in range(2):
            g.replay()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); g.replay(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1000)
    return statistics.median(ts)

M = int(os.environ.get("ROWS", "1"))
for kn in (sys.argv[1:] if __name__ == "__main__" else []):
    K, N = map(int, kn.split("x"))
    act, marlin, w4a16, _ = build(M, K, N)
    for f in (marlin, w4a16):
        for _ in range(3): f()
    gs = {"marlin": graph_of(marlin), "ours": graph_of(w4a16)}
    cold, hot = {k: [] for k in gs}, {k: [] for k in gs}
    for r in range(3):
        warm(0.5)
        replay_time(gs["ours"], act)                                  # thrown away
        for k in list(gs)[:: 1 if r % 2 == 0 else -1]:
            cold[k].append(replay_time(gs[k], act))
            hot[k].append(warm_time(gs[k]))
    MB = K * N / 2 / 1e6
    c, h = {k: min(v) for k, v in cold.items()}, {k: min(v) for k, v in hot.items()}
    print(f"{K:6d}x{N:5d} {MB:5.1f} MB rows={M}: cold ours {c['ours']:6.1f} marlin {c['marlin']:6.1f} (Marlin/ours {c['marlin']/c['ours']:.2f}) | "
          f"warm ours {h['ours']:6.1f} marlin {h['marlin']:6.1f} (Marlin/ours {h['marlin']/h['ours']:.2f}) | warm GB/s ours {MB/h['ours']*1e3:4.0f} marlin {MB/h['marlin']*1e3:4.0f}", flush=True)
