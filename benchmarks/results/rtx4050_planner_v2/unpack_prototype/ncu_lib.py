# launch the rebuilt (new unpack) or the original library of measure.py's case 6 a few times, for ncu
import sys, warnings, torch
from pathlib import Path
warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
for p in (str(HERE), "python", "benchmarks"):
    sys.path.insert(0, p)
import decode_probe as dp, swap, measure
from quantforge import e2e
M, K, N, _ = measure.CASES[6]
which = sys.argv[1]
lib = HERE / "builds" / f"{which}6" / "libqf_kernel.so"
if which == "old":
    k = e2e.W4A16GemmF16.build(M, K, N, 128, bias=False, pipeline_opts=measure.CASES[6][3], workdir=HERE / "builds" / "old6", chip="sm_89")
else:
    k = e2e.W4A16GemmF16(M, K, N, e2e.Compiled(lib, lib, {}), False)
layer = dp.Layer(K, N)
x = torch.rand(M, K, device="cuda", dtype=torch.float16) * 2 - 1
w = swap.permute(layer.packed) if which == "new" else layer.packed
y = torch.empty(M, N, device="cuda", dtype=torch.half)
for _ in range(6):
    torch.zeros(256 * 2 ** 20, dtype=torch.uint8, device="cuda").max(); x.max()
    k.launch(x, w, layer.scale, layer.zp, None, y)
torch.cuda.synchronize()
