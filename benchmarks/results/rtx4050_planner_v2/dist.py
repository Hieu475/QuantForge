# the distribution of one kernel's time: min / p25 / median / p75 / max, event timing and graph replay, activations cold or hot
import sys, warnings, torch
warnings.filterwarnings("ignore")
sys.path.insert(0, "python"); sys.path.insert(0, "benchmarks")
from quantforge import autotune as at
from quantforge.e2e import W4A16GemmF16, pack_int4
from compare_marlin_ops import graph_of, warm, _FLUSH
dev = "cuda"
exec(open(sys.argv[1]).read())            # cases
def samples(fn, x, hot, n=80):
    out = []
    for _ in range(n):
        at._flush_l2()
        if hot: x.max()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); b.synchronize()
        out.append(a.elapsed_time(b) * 1000)
    return sorted(out)
for rows, K, N, opts in cases:
    g = torch.Generator(device=dev).manual_seed(0)
    x = (torch.rand(rows, K, device=dev, generator=g) * 2 - 1).half()
    packed = pack_int4(torch.randint(0, 16, (K, N), device=dev, dtype=torch.int8, generator=g))
    scale = (torch.rand(K // 128, N, device=dev, generator=g) * 0.1 + 0.01).half()
    zero = torch.randint(0, 16, (K // 128, N), device=dev, dtype=torch.int8, generator=g)
    y = torch.empty(rows, N, device=dev, dtype=torch.half)
    print(f"== {rows} x {K} x {N}          min    p25    med    p75    max")
    for n, o in opts.items():
        k = W4A16GemmF16.build(rows, K, N, 128, bias=False, pipeline_opts=o)
        run = lambda k=k: k.launch(x, packed, scale, zero, None, y)
        gr = graph_of(run)
        warm(0.5)
        for label, fn, hot in (("event cold act", run, False), ("event hot act", run, True), ("graph hot act", gr.replay, True)):
            s = samples(fn, x, hot)
            q = lambda f: s[int(f * (len(s) - 1))]
            print(f"   {n:12s} {label:15s}" + "".join(f"{v:7.1f}" for v in (s[0], q(.25), q(.5), q(.75), s[-1])), flush=True)
