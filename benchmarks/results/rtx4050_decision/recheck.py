import re, sys, statistics
for f in sys.argv[1:]:
    cell, rows_ = None, []
    print("=====", f)
    bad = total = 0
    for line in open(f):
        m = re.match(r"== (\d+) rows, K=(\d+) N=(\d+)", line)
        if m:
            cell, rows_ = m.groups(), []
        m = re.search(r"planner: plain\s+([\d.]+)\s+best split/plain ([\d.]+) (TAKEN)?\s*alternating: plain\s+([\d.]+)\s+ratio ([\d.]+)", line)
        if m:
            plain, raw, taken, pa, alt = float(m[1]), float(m[2]), bool(m[3]), float(m[4]), float(m[5])
            fixed = raw + 1.5 / plain
            total += 1
            if abs(fixed - 0.88) > 0.0015 and (fixed <= 0.88) != taken:
                bad += 1
            rows_.append((fixed, taken, alt, plain))
        m = re.search(r"THROUGH OP: .*split/plain time ([\d.]+)\s+(split faster|split slower|overlap)", line)
        if m and rows_:
            F = [r[0] for r in rows_]; A = [r[2] for r in rows_]
            print(f"{cell[0]:>3} rows {cell[1]}x{cell[2]}: planner(sua) {min(F):.3f}..{max(F):.3f} med {statistics.median(F):.3f} | chon split {sum(r[1] for r in rows_)}/{len(rows_)} | "
                  f"xen ke {min(A):.3f}..{max(A):.3f}, <=0.88: {sum(a<=0.88 for a in A)}/{len(A)} | qua op {m[1]} {m[2]} | lech planner/op {100*(statistics.median(F)/float(m[1])-1):+.1f}%")
    print(f"  kiem tra: ti le da sua khop voi co TAKEN o {total-bad}/{total} luot (bo qua cac luot sat 0.88 trong sai so lam tron)")
