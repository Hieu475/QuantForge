"""For each global load in the K loop of a SASS listing (the backward branch around the first HMMA): how far later is a loaded register first read?"""
import re, sys
L = [l for l in open(sys.argv[1]) if re.match(r"\s*/\*[0-9a-f]{4}\*/\s+\S", l)]
ins = [(int(re.match(r"\s*/\*([0-9a-f]+)\*/", l).group(1), 16), re.sub(r"\s+", " ", l.split("*/", 1)[1].split(";")[0].strip())) for l in L]
back = [(a, int(m.group(1), 16)) for a, t in ins for m in [re.search(r"BRA.*?0x([0-9a-f]+)", t)] if m and int(m.group(1), 16) < a]
mma = next(a for a, t in ins if "HMMA" in t)
end, start = next((a, b) for a, b in back if b <= mma <= a)
body = [(a, t) for a, t in ins if start <= a <= end]
width = lambda op: 4 if ".128" in op else 3 if ".96" in op else 2 if ".64" in op else 1
def reads(t):
    t = re.sub(r"^@!?U?P\w+ ", "", t); op, _, rest = t.partition(" ")
    ops = rest.split(",")
    src = ops if op.startswith(("ST", "BRA", "CCTL")) else ops[1:]
    out = set()
    for k, o in enumerate(src):
        for m in re.finditer(r"\bR(\d+)", o):
            r = int(m.group(1)); n = 1
            if op.startswith("HMMA"): n = 4 if k < 1 else 2
            if op.startswith("ST") and k > 0: n = width(op)
            out.update(range(r, r + n))
    return out
first_mma = next(i for i, (a, t) in enumerate(body) if "HMMA" in t)
loads = [(i, t) for i, (a, t) in enumerate(body) if re.match(r"(@\S+ )?LDG(\.| )", t)]
print(f"K loop {len(body)} instructions, {len(loads)} global loads, first HMMA at #{first_mma}, HMMA count {sum('HMMA' in t for a, t in body)}")
for i, t in loads:
    op = t.split()[0]; dst = int(re.search(r" R(\d+)", t).group(1)); D = set(range(dst, dst + width(op)))
    for d in range(1, len(body) + 1):
        j = (i + d) % len(body)
        if reads(body[j][1]) & D:
            print(f"  #{i:3d} {t[:34]:34s} first read +{d:3d} (#{j:3d}) {body[j][1][:44]}"); break
