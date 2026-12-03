import re, statistics as st
def load(f):
    d = {}
    for l in open(f):
        m = re.match(r"\s*(\d+)x\s*(\d+)x\s*(\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)", l)
        if m:
            M, K, N = (int(m.group(i)) for i in (1, 2, 3)); d[K, N, M] = tuple(float(m.group(i)) for i in (4, 5, 6))
    return d
old = [load(f"old_{i}.txt") for i in (1, 2)]; new = [load(f"new_{i}.txt") for i in (1, 2)]
keys = list(old[0]); print("cells", [len(x) for x in old + new])
col = lambda runs, k, i: st.mean(r[k][i] for r in runs)
for i, name in ((0, "Marlin"), (1, "W4A16"), (2, "W4A8")):
    r = [col(old, k, i) / col(new, k, i) for k in keys]
    print(f"{name:6s} time old tool / fixed tool: geomean {st.geometric_mean(r):.3f}, min {min(r):.3f}, max {max(r):.3f}")
for i, name in ((2, "W4A8"), (1, "W4A16")):
    print(f"\n{name}/Marlin speed" + "".join(f"{M:>12d}" for M in (1,16,32,64,96,128,192,256)))
    for K, N in ((4096,4096),(4096,11008),(11008,4096),(8960,1536)):
        cells = [f"{col(old,(K,N,M),0)/col(old,(K,N,M),i):.2f}->{col(new,(K,N,M),0)/col(new,(K,N,M),i):.2f}" for M in (1,16,32,64,96,128,192,256)]
        print(f"{K:5d} x {N:5d}" + "".join(f"{c:>12s}" for c in cells))
    for lab, runs in (("old", old), ("fixed", new)):
        ratios = {k: col(runs,k,0)/col(runs,k,i) for k in keys}
        big = [v for (K,N,M), v in ratios.items() if M >= 64]
        print(f"  {lab:5s}: cells above 1.00: {sum(v > 1.005 for v in ratios.values())}/{len(ratios)}; geomean at >= 64 rows {st.geometric_mean(big):.3f}; geomean all {st.geometric_mean(ratios.values()):.3f}")
    for lab, runs in (("old", old), ("fixed", new)):
        rep = [abs((runs[0][k][0]/runs[0][k][i])/(runs[1][k][0]/runs[1][k][i]) - 1) for k in keys]
        print(f"  {lab:5s} tool, run 1 vs run 2, ratio difference: median {100*st.median(rep):.1f} %, max {100*max(rep):.1f} %")
