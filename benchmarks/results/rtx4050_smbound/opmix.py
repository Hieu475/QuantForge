import csv, re, sys, collections
W = int(sys.argv[1]) * int(sys.argv[2]) // 2            # packed weight bytes
num = lambda s: float(re.sub(r"[^\d]", "", s) or 0)
res = {}
for f in ("ours_source.csv", "marlin_source.csv"):
    R = list(csv.reader(open(f)))
    hi = next(i for i, r in enumerate(R) if "Source" in r and "Instructions Executed" in r)
    h = R[hi]; c = {k: i for i, k in enumerate(h)}
    D = [r for r in R[hi + 1:] if len(r) == len(h)]
    ex = collections.Counter(); st = collections.Counter(); reasons = collections.Counter(); T = 0
    for r in D:
        src = r[c["Source"]].split()
        if not src: continue
        op = src[1] if src[0].startswith("@") else src[0]
        base = op.split(".")[0]
        if base in ("LDS", "STS", "LDSM", "LDG", "LDGSTS", "HMMA", "BAR", "ATOMG", "RED", "MEMBAR", "DEPBAR", "LDC", "ULDC"): key = base
        elif re.match(r"(F|H)(ADD|MUL|FMA|FMA32I|ADD32I|MUL32I|2FP2|MNMX|SET|SETP)", base) or base in ("HFMA2", "HADD2", "HMUL2", "F2F", "I2F", "F2I"): key = "float/half ALU"
        elif base in ("MOV", "UMOV"): key = "MOV"
        else: key = "int/logic/other"
        n = num(r[c["Instructions Executed"]]); ex[key] += n
        s = num(r[c["Warp Stall Sampling (All Samples)"]]); st[key] += s; T += s
        for k, i in c.items():
            if k.startswith("stall_") and "Not Issued" not in k: reasons[k] += num(r[i])
    res[f] = ex
    tot = sum(ex.values())
    print(f"== {f.split('_')[0]}: {tot/1e3:.0f}k warp instructions, {tot/W*1024:.1f} per KB of weights")
    for k, v in ex.most_common():
        print(f"   {k:16s} {v/W*1024:7.2f} /KB  ({100*v/tot:4.1f}% of instr, {100*st[k]/max(T,1):4.1f}% of stall samples)")
    RT = sum(reasons.values())
    print("   stall reasons: " + ", ".join(f"{k[6:].split(' ')[0]} {100*v/RT:.0f}%" for k, v in reasons.most_common(7)))
