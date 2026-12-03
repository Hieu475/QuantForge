"""PROTOTYPE: what would a nibble order that suits the f16x2 unpack be worth? Takes a compiled W4A16 kernel, rewrites the INT4 unpack in its PTX to two
instructions per pair of weights, and rebuilds the library. The new kernel is exact when its packed weights have the nibbles of every 32-bit word
re-ordered: column 2j at bits 4j.., column 2j+1 at bits 16+4j.. (`permute`). Nothing else of the kernel changes."""
import os
import re
import subprocess
from pathlib import Path

MAGIC = "1686135936"      # 0x6480_6480: two f16 values 1152

R = r"(%r\d+)"
PAIR0 = re.compile(rf"and\.b32\s+{R}, {R}, 15;")
PAIRJ = re.compile(rf"bfe\.u32\s+{R}, {R}, (\d+), 4;")
SHIFT = re.compile(rf"(?:shl\.b32|shr\.u32)\s+{R}, {R}, (\d+);")
MASK = re.compile(rf"and\.b32\s+{R}, {R}, 983040;")
OR = re.compile(rf"or\.b32\s+{R}, {R}, {R};")
FINAL = re.compile(rf"or\.b32\s+{R}, {R}, {MAGIC};")


def rewrite(ptx: str):
    """(new PTX, number of weight pairs rewritten)."""
    lines = ptx.split("\n")
    out, i, count = [], 0, 0
    while i < len(lines):
        group = [ln.strip() for ln in lines[i:i + 5]]
        if len(group) == 5:
            m0, mj = PAIR0.fullmatch(group[0]), PAIRJ.fullmatch(group[0])
            sh, mk, o1, fin = SHIFT.fullmatch(group[1]), MASK.fullmatch(group[2]), OR.fullmatch(group[3]), FINAL.fullmatch(group[4])
            if (m0 or mj) and sh and mk and o1 and fin:
                first = m0 or mj
                tmp, word = first.group(1), first.group(2)
                j = 0 if m0 else int(mj.group(3)) // 8
                ok = (sh.group(2) == word and mk.group(2) == sh.group(1) and {o1.group(2), o1.group(3)} == {tmp, mk.group(1)}
                      and fin.group(2) == o1.group(1) and (m0 or int(mj.group(3)) % 8 == 0))
                if ok:
                    if j == 0:
                        out.append(f"\tand.b32 \t{tmp}, {word}, 983055;")
                    else:
                        out.append(f"\tshr.u32 \t{sh.group(1)}, {word}, {4 * j};")
                        out.append(f"\tand.b32 \t{tmp}, {sh.group(1)}, 983055;")
                    out.append(f"\tor.b32 \t{fin.group(1)}, {tmp}, {MAGIC};")
                    i += 5
                    count += 1
                    continue
        out.append(lines[i])
        i += 1
    return "\n".join(out), count


def escape(text: str) -> str:
    return "".join(c if 32 <= ord(c) < 127 and c not in '"\\' else f"\\{ord(c):02X}" for c in text)


def rebuild(lowered: Path, workdir: Path, e2e) -> tuple:
    """(library with the rewritten unpack, pairs rewritten, ptxas report of the new PTX)."""
    workdir.mkdir(parents=True, exist_ok=True)
    text = Path(lowered).read_text()
    m = re.search(r'assembly = "((?:[^"\\]|\\.)*)"', text, re.S)
    raw = re.sub(r"\\([0-9A-Fa-f]{2})", lambda x: chr(int(x.group(1), 16)), m.group(1))
    new, count = rewrite(raw)
    new_lowered = workdir / "lowered.mlir"
    new_lowered.write_text(text[:m.start(1)] + escape(new) + text[m.end(1):])
    ll, obj, lib = workdir / "host.ll", workdir / "host.o", workdir / "libqf_kernel.so"
    subprocess.run([e2e._find_llvm_tool("mlir-translate"), "--mlir-to-llvmir", str(new_lowered), "-o", str(ll)], check=True)
    subprocess.run([e2e._find_llvm_tool("llc"), "-O2", "-relocation-model=pic", "-filetype=obj", str(ll), "-o", str(obj)], check=True)
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    subprocess.run(["gcc", "-O2", "-fPIC", "-shared", str(obj), str(e2e.RUNTIME_SRC), "-o", str(lib), f"-I{cuda / 'include'}", "-L/usr/lib/x86_64-linux-gnu",
                    f"-L{cuda / 'lib64'}", "-lcuda"], check=True)
    ptx = {"w4a16_gemm_f16_kernel": new.rstrip("\x00")}
    return lib, count, e2e.ptxas_check(ptx, "sm_89", str(workdir))


def permute(packed):
    """int8 [K, N/2] (column 2i in the low nibble of byte i) -> the order the rewritten kernel reads."""
    import torch

    w = packed.contiguous().view(torch.int32)
    out = torch.zeros_like(w)
    for i in range(8):
        out |= ((w >> (4 * i)) & 0xF) << (4 * (i // 2) + 16 * (i % 2))
    return out.view(torch.int8).view_as(packed).contiguous()
