import os, sys, re, subprocess, collections, tempfile, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python")
from quantforge.e2e import W4A16GemmAtomic, W4A16GemmF16, ptxas_check
o = "decode=true block-tile-n=64 warp-tile-n=16 block-tile-k=128 smem-stages=1 prefetch-distance=1"
for name, build in (("plain f16-store", lambda z: W4A16GemmF16.build(16, 3584, 3584, 128, pipeline_opts=o, zp8=z)),
                    ("split-K atomic ", lambda z: W4A16GemmAtomic.build(16, 3584, 3584, 128, 2, pipeline_opts=o, zp8=z))):
    for z in (False, True):
        k = build(z)
        d = tempfile.mkdtemp()
        rep = ptxas_check(k.compiled.ptx, "sm_89", d)
        regs = re.findall(r"Used (\d+) registers", rep); smem = re.findall(r"(\d+) bytes smem", rep)
        (n, text), = k.compiled.ptx.items()
        p = f"{d}/{n}.ptx"; obj = f"{d}/k.cubin"
        subprocess.run(["/usr/local/cuda/bin/ptxas", "-arch=sm_89", p, "-o", obj], check=True, capture_output=True)
        sass = subprocess.run(["/usr/local/cuda/bin/cuobjdump", "-sass", obj], capture_output=True, text=True).stdout
        ops = collections.Counter(m.group(1).split(".")[0] for m in re.finditer(r"/\*[0-9a-f]{4}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_.]+)", sass))
        ptxc = collections.Counter(re.findall(r"^\s+(?:@!?%p\d+\s+)?([a-z][\w.]*)\s", text, re.M))
        keys = ("LOP3", "SHF", "PRMT", "IMAD", "SGXT", "HADD2", "HMUL2", "HFMA2", "LDG", "LDGSTS", "STS", "LDSM", "HMMA", "LDS", "MOV")
        print(f"{name} zp8={int(z)}: regs {regs} smem {smem} | SASS static total {sum(ops.values())}: " + " ".join(f"{x}={ops[x]}" for x in keys if ops[x]))
        print(f"      PTX: sub.f16x2={ptxc['sub.f16x2']} mul.f16x2={ptxc['mul.f16x2']} add.f16x2={ptxc['add.f16x2']} ld.global(any)={sum(v for x, v in ptxc.items() if x.startswith('ld.global'))} "
              f"cp.async={sum(v for x, v in ptxc.items() if x.startswith('cp.async'))} 0x6488={text.count('25736') + text.lower().count('0x6488')} lines={len(text.splitlines())}")
