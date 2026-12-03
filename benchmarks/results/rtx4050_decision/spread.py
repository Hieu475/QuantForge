"""Why does the same kernel read differently? One 32-row kernel with the 3090 plan's options and a similar blocks-per-SM ratio (1.7).
Factors, one at a time: repeated planner readings on the same buffers; the samples themselves; new buffers; an idle gap (as during compilation);
another kernel just before. Each reading is the planner's: median of 40 samples, L2 flushed, activations hot."""
import statistics, sys, time, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python")
import torch
from quantforge import autotune as at
from quantforge.e2e import W4A16GemmF16, pack_int4
K, N, G, M = 3584, 1088, 128, 32
OPTS = "block-tile-m=32 warp-tile-m=16 warp-tile-n=16 block-tile-n=32 block-tile-k=128 smem-stages=1 prefetch-distance=1"
k = W4A16GemmF16.build(M, K, N, G, bias=False, pipeline_opts=OPTS)
def buffers(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randint(0, 16, (K, N), device="cuda", dtype=torch.int8, generator=g)
    p = pack_int4(q); s = (torch.rand(K // G, N, device="cuda", generator=g) * .02 + .002).half(); z = torch.full((K // G, N), 8, dtype=torch.int8, device="cuda")
    x = torch.randn(M, K, device="cuda", generator=g).half(); y = torch.empty(M, N, device="cuda", dtype=torch.half)
    return x, p, s, z, y
def reading(b):
    x, p, s, z, y = b
    return at.event_time(lambda: k.launch(x, p, s, z, None, y), hot=(x,), stat="median") * 1e6
def samples(b, n=200):
    x, p, s, z, y = b; out = []
    for _ in range(n):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        at._flush_l2(); x.max(); e0.record(); k.launch(x, p, s, z, None, y); e1.record(); e1.synchronize(); out.append(e0.elapsed_time(e1) * 1000)
    return out
def show(label, v):
    print(f"{label:58s} min {min(v):6.1f}  median {statistics.median(v):6.1f}  max {max(v):6.1f}  spread {100 * (max(v) / min(v) - 1):4.1f} %", flush=True)
base = buffers(0); reading(base)
show("A. 12 readings, same buffers, back to back", [reading(base) for _ in range(12)])
s = sorted(samples(base)); print("   200 single samples, quantiles 1/10/25/50/75/90/99 %: " + " ".join(f"{s[int(q * 199)]:.1f}" for q in (.01, .1, .25, .5, .75, .9, .99)))
keep = [buffers(i) for i in range(1, 9)]
show("B. one reading on each of 8 other buffer sets", [reading(b) for b in keep])
show("B2. the same 8 buffer sets again (does a set keep its value?)", [reading(b) for b in keep])
print("   per set, 1st -> 2nd pass: " + "  ".join(f"{reading(b):.1f}/{reading(b):.1f}" for b in keep))
out = []
for gap in (0.0, 0.05, 0.5, 2.0, 5.0):
    r = []
    for _ in range(3):
        time.sleep(gap); r.append(reading(base))
    out.append((gap, r))
print("C. readings after the GPU sat idle: " + " | ".join(f"{g:>4}s: " + " ".join(f"{v:.1f}" for v in r) for g, r in out))
a = torch.randn(2048, 2048, device="cuda", dtype=torch.half)
def busy(sec):
    end = time.time() + sec
    while time.time() < end:
        a @ a; torch.cuda.synchronize()
out = []
for _ in range(5):
    busy(0.5); out.append((reading(base), reading(base)))
print("D. first / second reading right after 0.5 s of dense matmuls: " + "  ".join(f"{u:.1f}/{v:.1f}" for u, v in out))
