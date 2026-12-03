import csv, re, sys, collections
W = int(sys.argv[1]) * int(sys.argv[2]) // 2
num = lambda s: float(re.sub(r"[^\d]", "", s) or 0)
for f in ("ours_source.csv", "marlin_source.csv"):
    R = list(csv.reader(open(f)))
    hi = next(i for i, r in enumerate(R) if "Source" in r and "Instructions Executed" in r)
    h = R[hi]; c = {k: i for i, k in enumerate(h)}
    D = [r for r in R[hi + 1:] if len(r) == len(h)]
    ex = collections.Counter()
    for r in D:
        src = r[c["Source"]].split()
        if src: ex[src[1] if src[0].startswith("@") else src[0]] += num(r[c["Instructions Executed"]])
    print(f"== {f.split('_')[0]} ({len(D)} static instructions): per KB of weights, top 28 opcodes")
    items = [f"{k} {v/W*1024:.1f}" for k, v in ex.most_common(28)]
    for i in range(0, len(items), 4): print("   " + " | ".join(f"{s:28s}" for s in items[i:i+4]))
