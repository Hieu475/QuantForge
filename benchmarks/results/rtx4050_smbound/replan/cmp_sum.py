import re, math, statistics
def load(f):
    out = {}
    for l in open(f):
        m = re.match(r"\s*(\d+)x\s*(\d+)x\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)x", l)
        if m:
            M, K, N = int(m[1]), int(m[2]), int(m[3]); out[K, N, M] = (float(m[4]), float(m[5]))
    return out
R = {s: [load(f"cmp_{s}_{i}.txt") for i in (1, 2)] for s in ("old", "new")}
print(f"{'KxN':>10} {'hang':>4} | W4A16 us: cu (2 luot)   moi (2 luot)  | nhanh hon | Marlin/W4A16: cu -> moi")
gm = {}
for key in R["old"][0]:
    o = [r[key][1] for r in R["old"]]; n = [r[key][1] for r in R["new"]]
    mo = statistics.mean(r[key][0] / r[key][1] for r in R["old"]); mn = statistics.mean(r[key][0] / r[key][1] for r in R["new"])
    sp = statistics.mean(o) / statistics.mean(n)
    sure = "+" if max(n) < min(o) else "-" if min(n) > max(o) else "="
    gm.setdefault(key[2], []).append((sp, mo, mn))
    print(f"{key[0]:>5}x{key[1]:<4} {key[2]:>4} | {o[0]:7.1f} {o[1]:7.1f}      {n[0]:7.1f} {n[1]:7.1f}    | {sp:6.3f}x {sure} | {mo:.2f} -> {mn:.2f}")
g = lambda v: math.exp(sum(map(math.log, v)) / len(v))
for M, v in gm.items():
    print(f"geomean {M:3d} hang: nhanh hon {g([a for a, _, _ in v]):.3f}x | Marlin/W4A16 {g([b for _, b, _ in v]):.2f} -> {g([c for _, _, c in v]):.2f}")
noise = [max(r[0][k][1], r[1][k][1]) / min(r[0][k][1], r[1][k][1]) for r in R.values() for k in r[0]]
mnoise = [max(a[k][0] for a in R['old'] + R['new']) / min(a[k][0] for a in R['old'] + R['new']) for k in R['old'][0]]
print(f"nhieu giua 2 luot cung ben (W4A16): trung vi {100*(statistics.median(noise)-1):.1f} %, lon nhat {100*(max(noise)-1):.1f} % | Marlin qua 4 luot: trung vi {100*(statistics.median(mnoise)-1):.1f} %")
