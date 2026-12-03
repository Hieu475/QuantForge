"""EXPERIMENT (not product code): rewrite the PTX of a compiled 16-row kernel so that ptxas cannot hoist the dequantisation of unrolled copy B to the
top of the loop. A shared-memory word, zeroed before the loop, is read after the last barrier of copy A and OR-ed into every register that copy B takes
from the loads of the previous iteration."""
import os, re, sys
from pathlib import Path
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python")
from quantforge import e2e

def fence(ptx):
    lines = ptx.split("\n")
    s = e = None
    for i, l in enumerate(lines):                       # the K loop: the backward branch with the MMAs inside
        m = re.search(r"\bbra\s+(\$L\w+);", l)
        if m:
            j = next((j for j in range(i) if lines[j].startswith(m.group(1) + ":")), None)
            if j is not None and sum("mma.sync" in x for x in lines[j:i]) >= 2:
                s, e = j, i
                break
    assert s is not None, "K loop not found"
    waits = [i for i in range(s, e) if "cp.async.wait_group" in lines[i]]
    assert len(waits) == 2, "expects the 2x unrolled loop"
    # the barrier after copy A's wait publishes copy A; copy A's MMAs follow; copy B begins after copy A's closing barrier
    bars = [i for i in range(waits[0], waits[1]) if "bar.sync" in lines[i]]
    start_b = bars[1]
    regs = []                                   # (register, is_vector_member) loaded in copy B (the loads of the second half)
    for i in range(start_b, e):
        m = re.match(r"\s*ld\.global\.(?:v\d\.)?(?:u32|b32)\s+(\{[^}]*\}|%r\d+),", lines[i])
        if m:
            regs += re.findall(r"%r\d+", m.group(1))
    assert regs, "no loads in copy B"
    f = [f"\t{{ .reg .b32 qfz; mov.u32 qfz, __qf_fence; }}"]
    fence_code = ["\t.reg .b32 %qfz;", ]
    ins = ["\tld.shared.u32 \t%qfv, [__qf_fence];"] + [f"\tor.b32 \t{r}, {r}, %qfv;" for r in regs]
    lines[start_b + 1:start_b + 1] = ins
    body_start = next(i for i, l in enumerate(lines) if l.strip() == "{" and i > next(j for j, x in enumerate(lines) if ".entry" in x))
    lines[body_start + 1:body_start + 1] = ["\t.shared .align 16 .b8 __qf_fence[16];", "\t.reg .b32 %qfv;"]
    first_bar = next(i for i in range(body_start, len(lines)) if "bar.sync" in lines[i])
    lines[first_bar:first_bar] = ["\t{", "\t.reg .b32 qf0;", "\tmov.u32 \tqf0, 0;", "\tst.shared.u32 \t[__qf_fence], qf0;", "\t}"]
    return "\n".join(lines), len(regs)

_real = e2e.compile_ir
def patched(ir, workdir=None, chip="sm_80", pipeline_opts=""):
    c = _real(ir, workdir=workdir, chip=chip, pipeline_opts=pipeline_opts)
    mode = os.environ.get("PTXMODE", "")
    if not mode and ("prefetch-unroll=true" not in pipeline_opts or os.environ.get("FENCE") != "1"):
        return c
    work = Path(os.path.join(os.environ["FENCE_DIR"], str(abs(hash((ir, pipeline_opts)))))); work.mkdir(parents=True, exist_ok=True)
    e2e._compile_ir_uncached(ir, work, chip, pipeline_opts)
    ll = (work / "host.ll").read_text()
    m = re.search(r'(@(\w+)_bin_cst = internal constant )\[(\d+) x i8\] c"((?:[^"\\]|\\[0-9A-F]{2})*)"', ll)
    raw = re.sub(rb"\\([0-9A-F]{2})", lambda g: bytes([int(g.group(1), 16)]), m.group(4).encode())
    text = raw.rstrip(b"\0").decode()
    if mode == "nowait":      # TIMING ONLY (wrong results): the waits inside the K loop let one group of activation copies stay pending
        ls = text.split("\n"); n = 0
        for i, l in enumerate(ls):
            m = re.search(r"\bbra\s+(\$L\w+);", l)
            if not m:
                continue
            j = next((j for j in range(i) if ls[j].startswith(m.group(1) + ":")), None)
            if j is not None and sum("mma.sync" in x for x in ls[j:i]) >= 2:
                for k in range(j, i):
                    if "cp.async.wait_group 0;" in ls[k]:
                        ls[k] = ls[k].replace("wait_group 0;", "wait_group 1;"); n += 1
                break
        assert n >= 1, "no wait in the loop"
        new = "\n".join(ls)
    else:
        new, n = fence(text)
    data = new.encode() + b"\0"
    esc = "".join(chr(b) if 32 <= b < 127 and b not in (34, 92) else f"\\{b:02X}" for b in data)
    ll = ll[:m.start()] + f'{m.group(1)}[{len(data)} x i8] c"{esc}"' + ll[m.end():]
    (work / "host.ll").write_text(ll); (work / "fenced.ptx").write_text(new)
    obj, lib = work / "host.o", work / "libqf_fenced.so"
    e2e._run([e2e._find_llvm_tool("llc"), "-O2", "-relocation-model=pic", "-filetype=obj", str(work / "host.ll"), "-o", str(obj)])
    cuda = Path("/usr/local/cuda")
    e2e._run(["gcc", "-O2", "-fPIC", "-shared", str(obj), str(e2e.RUNTIME_SRC), "-o", str(lib), f"-I{cuda/'include'}", "-L/usr/lib/x86_64-linux-gnu", f"-L{cuda/'lib64'}", "-lcuda"])
    return e2e.Compiled(lib, c.lowered if hasattr(c, "lowered") else work / "lowered.mlir", {})
e2e.compile_ir = patched
