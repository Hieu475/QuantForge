import csv, sys, re
R = list(csv.reader(open(sys.argv[1]))); h = R[1]; D = [r for r in R[2:] if len(r) == len(h)]
num = lambda s: float(re.sub(r"[^\d]", "", s) or 0)
cols = {k: i for i, k in enumerate(h)}
tot = cols["Warp Stall Sampling (All Samples)"]
T = sum(num(r[tot]) for r in D)
reason = [(k, i) for k, i in cols.items() if k.startswith("stall_") and "Not Issued" not in k]
print(f"{len(D)} instructions, {T:.0f} stall samples")
agg = sorted(((sum(num(r[i]) for r in D) / T, k) for k, i in reason), reverse=True)[:8]
print("by reason: " + ", ".join(f"{k} {100*v:.0f}%" for v, k in agg))
print("top instructions (share of all samples, main reason, executed, instruction):")
for n, r in sorted(enumerate(D), key=lambda t: -num(t[1][tot]))[:22]:
    why = max(reason, key=lambda x: num(r[x[1]]))
    print(f"  {100*num(r[tot])/T:5.1f}%  {why[0][6:30]:24s} x{int(num(r[cols['Instructions Executed']])):6d}  #{n:3d} {r[cols['Source']][:70]}")
