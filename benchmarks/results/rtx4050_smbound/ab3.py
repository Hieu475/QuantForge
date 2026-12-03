"""Through the op, same schedules. O: compiler before the split-K load fix; N: fixed; Z: fixed + kernels for symmetric weights (marker); N2: N again
(A/A). 3 CUDA graphs per side, alternating order, first timing after each warm-up thrown away. A verdict needs non-overlapping ranges of the graphs.
FORCE="rows:S:opts;..." forces split-K plans for the shapes given (limits lifted), e.g. the plans an RTX 3090 uses for 18944 x 3584."""
import json, os, sys, statistics, tempfile, shutil, re, warnings
warnings.filterwarnings("ignore")
os.environ["QUANTFORGE_NO_KERNEL_CACHE"] = "1"
ROOT = "/home/nguyen_quoc_hieu/QuantForge"
sys.path[:0] = [ROOT + "/python", ROOT + "/benchmarks", os.path.dirname(os.path.abspath(__file__))]
NEW = os.path.expanduser("~/.cache/quantforge/build"); OLD = os.path.expanduser("~/.cache/quantforge/build_old")
cache = os.path.join(tempfile.mkdtemp(), "tune.json"); shutil.copy(os.environ["QUANTFORGE_TUNE_CACHE"], cache); os.environ["QUANTFORGE_TUNE_CACHE"] = cache
import torch
import decode_probe as dp
from quantforge import atomic_plan, autotune as at, torch_ops as qt
from compare_marlin_ops import graph_of, replay_time, warm
from repro import warm_time

MODE = os.environ.get("MODE", "cold")
ROWS = [int(r) for r in os.environ.get("ROWS", "1,16,32,64,128,256").split(",")]
FORCE = [f.split(":", 2) for f in os.environ.get("FORCE", "").split(";") if f]
SIDES = {"O": (OLD, False), "N": (NEW, False), "Z": (NEW, True), "N2": (NEW, False)}
print(f"{torch.cuda.get_device_name()}; {MODE} weights; us through the op; forced plans: {len(FORCE)}", flush=True)
for kn in sys.argv[1:]:
    K, N = map(int, kn.split("x"))
    layer = dp.Layer(K, N)
    os.environ["QUANTFORGE_BUILD_DIR"] = NEW
    atomic_plan.preplan(K, N, 128)
    if FORCE:
        atomic_plan.MIN_RATIO, atomic_plan.MAX_N, atomic_plan.MAX_N_SKINNY = 0.0, 1 << 30, 1 << 30
        d = dict(at._load())
        for r, S, opts in FORCE:
            d[dp.keys(int(r), K, N)[0]] = f"{S}|{opts}"
        open(cache, "w").write(json.dumps(d))
    mark = qt.zero_point_mark(layer.zp)
    for M in ROWS:
        layer.acts.setdefault(M, torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1)
        act = layer.acts[M]; ref = act.float() @ layer.dense
        graphs, keep, ldg = {s: [] for s in SIDES}, [], {}
        for i in range(3):
            for s in (list(SIDES) if i % 2 == 0 else list(SIDES)[::-1]):
                os.environ["QUANTFORGE_BUILD_DIR"], marked = SIDES[s]
                qt.clear_cache()
                run = lambda m=mark if marked else None: torch.ops.quantforge.w4a16_gemm(act, layer.packed, layer.scale, layer.zp, 128, None, "none", m)
                y = run()
                assert ((y.float() - ref).abs().max() / ref.abs().max()).item() < 0.01, (kn, M, s)
                split = [k for k in qt._kernels_atomic.values() if getattr(k, "_fn", None)]
                used = split or [k for k in qt._kernels_f16.values() if getattr(k, "_fn", None)]
                ldg[s] = (("split" if split else "plain"), len(re.findall(r"\sld\.global", "".join(used[-1].compiled.ptx.values()))))
                graphs[s].append(graph_of(run)); keep.append((run, list(qt._kernels_atomic.values()), list(qt._kernels_f16.values())))
        timer = replay_time if MODE == "cold" else (lambda g, a: warm_time(g, 30))
        times = {(s, i): [] for s in SIDES for i in range(3)}
        order = [(s, i) for i in range(3) for s in (list(SIDES) if i % 2 == 0 else list(SIDES)[::-1])]
        for rnd in range(3):
            warm(0.5); timer(graphs["N"][0], act)
            for s, i in order if rnd % 2 == 0 else order[::-1]:
                times[s, i].append(timer(graphs[s][i], act))
        per = {s: [statistics.median(times[s, i]) for i in range(3)] for s in SIDES}
        med = {s: statistics.median(v) for s, v in per.items()}
        def cmp(a, b):
            v = "+" if max(per[b]) < min(per[a]) else "-" if min(per[b]) > max(per[a]) else "="
            return f"{med[a]/med[b]:.3f}x {v}"
        print(f"{K:6d}x{N:5d} rows={M:3d} {ldg['N'][0]:5s} ld.global O/N/Z {ldg['O'][1]:2d}/{ldg['N'][1]:2d}/{ldg['Z'][1]:2d} | O {med['O']:7.1f} N {med['N']:7.1f} Z {med['Z']:7.1f} | "
              f"fix N vs O {cmp('O','N')} | zp8 Z vs N {cmp('N','Z')} | total Z vs O {cmp('O','Z')} | A/A {cmp('N','N2')}", flush=True)
    del layer; torch.cuda.empty_cache()
print("DONE ab3")
