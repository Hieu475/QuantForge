"""Through the op, same schedules: general kernels (A) against the kernels for symmetric weights (B), and A against A again (A2, the noise floor).
Several CUDA graphs per side, alternating order, the first timing after each warm-up thrown away. cold: L2 flushed before every call; warm: not."""
import os, sys, statistics, warnings
warnings.filterwarnings("ignore")
ROOT = "/home/nguyen_quoc_hieu/QuantForge"
sys.path[:0] = [ROOT + "/python", ROOT + "/benchmarks", os.path.dirname(os.path.abspath(__file__))]
import torch
import decode_probe as dp
from quantforge import atomic_plan, torch_ops as qt
from compare_marlin_ops import graph_of, replay_time, warm
from repro import warm_time

MODES = tuple(os.environ.get("MODES", "cold").split(","))
ROWS = [int(r) for r in os.environ.get("ROWS", "1,16,32,64,128,256").split(",")]
print(f"{torch.cuda.get_device_name()}; us; verdict only if the ranges of the {3} graphs of two sides do not overlap", flush=True)
for kn in sys.argv[1:]:
    K, N = map(int, kn.split("x"))
    layer = dp.Layer(K, N)
    atomic_plan.preplan(K, N, 128)
    mark = qt.zero_point_mark(layer.zp)
    assert mark.numel() == 1
    for M in ROWS:
        layer.acts.setdefault(M, torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1)
        act = layer.acts[M]
        ref = act.float() @ layer.dense
        sides = {"A": None, "B": mark, "A2": None}
        graphs, keep = {s: [] for s in sides}, []
        for i in range(3):
            for s in (list(sides) if i % 2 == 0 else list(sides)[::-1]):
                qt.clear_cache()
                run = lambda m=sides[s]: torch.ops.quantforge.w4a16_gemm(act, layer.packed, layer.scale, layer.zp, 128, None, "none", m)
                y = run()
                assert ((y.float() - ref).abs().max() / ref.abs().max()).item() < 0.01, (kn, M, s)
                caches = (qt._kernels_f16, qt._kernels_atomic)
                used = [k[-1] for c in caches for k in c]
                assert (s == "B") == any(used) or not used, (s, used)
                graphs[s].append(graph_of(run)); keep.append((run, [list(c.values()) for c in caches]))
        for mode in MODES:
            timer = replay_time if mode == "cold" else (lambda g, a: warm_time(g, 30))
            times = {(s, i): [] for s in sides for i in range(3)}
            order = [(s, i) for i in range(3) for s in (list(sides) if i % 2 == 0 else list(sides)[::-1])]
            for rnd in range(3):
                warm(0.5)
                timer(graphs["A"][0], act)
                for s, i in order if rnd % 2 == 0 else order[::-1]:
                    times[s, i].append(timer(graphs[s][i], act))
            per = {s: [statistics.median(times[s, i]) for i in range(3)] for s in sides}
            med = {s: statistics.median(v) for s, v in per.items()}
            verdict = lambda x, y: "faster" if max(per[y]) < min(per[x]) else "slower" if min(per[y]) > max(per[x]) else "overlap"
            print(f"{K:6d}x{N:5d} rows={M:3d} {mode}: general {med['A']:8.1f}  zp8 {med['B']:8.1f}  speedup {med['A']/med['B']:.3f}x {verdict('A','B'):7s} | A/A {med['A']/med['A2']:.3f}x {verdict('A','A2')}", flush=True)
    del layer; torch.cuda.empty_cache()
print("DONE ab_zp8")
