"""Decode the scheduling control bits of an Ampere / Ada SASS listing (high 64-bit word: stall[41:44] yield[45] write-barrier[46:48]
read-barrier[49:51] wait-mask[52:57]) and follow which instructions of the K loop wait for which global loads."""
import re, sys
raw = open(sys.argv[1]).read().split("\n")
ins = []
for i, l in enumerate(raw):
    m = re.match(r"\s*/\*([0-9a-f]{4})\*/\s+(.*?);\s*/\* 0x([0-9a-f]{16}) \*/", l)
    if m:
        hi = int(re.search(r"/\* 0x([0-9a-f]{16}) \*/", raw[i + 1]).group(1), 16)
        ins.append((int(m.group(1), 16), re.sub(r"\s+", " ", m.group(2).strip()), (hi >> 46) & 7, (hi >> 52) & 0x3F))
back = [(a, int(m.group(1), 16)) for a, t, _, _ in ins for m in [re.search(r"BRA.*?0x([0-9a-f]+)", t)] if m and int(m.group(1), 16) < a]
mma = next(a for a, t, _, _ in ins if "HMMA" in t)
end, start = next((a, b) for a, b in back if b <= mma <= a)
body = [x for x in ins if start <= x[0] <= end]
pending = {}                      # scoreboard barrier -> loads that set it and have not been waited for
for rnd in range(2):              # twice around the loop: what is pending at the loop top comes from the previous iteration
    for k, (a, t, wr, wait) in enumerate(body):
        done = [(b, p) for b, p in pending.items() if wait >> b & 1]
        for b, p in done:
            ld = [f"#{j}" for j, kind in p if kind == "LDG"]
            cp = [f"#{j}" for j, kind in p if kind == "LDGSTS"]
            if rnd == 1 and (ld or cp):
                print(f"  #{k:3d} {t[:38]:38s} waits on SB{b}: " + (f"global loads {' '.join(ld)} " if ld else "") + (f"async copies {' '.join(cp)}" if cp else ""))
            del pending[b]
        if wr != 7:
            kind = "LDGSTS" if "LDGSTS" in t else "LDG" if re.match(r"(@\S+ )?LDG[ .]", t) else "other"
            pending.setdefault(wr, []).append((k, kind))
bars = [(k, t) for k, (a, t, wr, w) in enumerate(body) if t.startswith(("BAR.SYNC", "DEPBAR", "LDGDEPBAR"))]
print("  barriers in the loop:", [(k, t.split()[0], f"wait-mask {body[k][3]:06b}") for k, t in bars])
print("  global loads at:", [k for k, (a, t, wr, w) in enumerate(body) if re.match(r"(@\S+ )?LDG[ .]", t)])
