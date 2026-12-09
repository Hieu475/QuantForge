import glob, heapq, sys, numpy as np
from safetensors import safe_open
d = glob.glob(sys.argv[1] + "/snapshots/*")[0]
key = sys.argv[2]
for f in glob.glob(d + "/*.safetensors"):
    with safe_open(f, "pt") as s:
        if key in s.keys():
            q = s.get_tensor(key).numpy().astype(np.uint32)
            break
nib = np.stack([(q >> (4 * i)) & 15 for i in range(8)]).transpose(1, 0, 2).reshape(-1)   # K-major order, one nibble per weight
L = 1024
n = (nib.size // L) * L
nib = nib[:n].astype(np.uint8)
S = n // L
cnt = np.bincount(nib, minlength=16).astype(np.float64)
def lengths(c):
    h = [(float(x), [i]) for i, x in enumerate(c)]
    heapq.heapify(h)
    ln = np.zeros(16, int)
    while len(h) > 1:
        a = heapq.heappop(h)
        b = heapq.heappop(h)
        for i in a[1] + b[1]:
            ln[i] += 1
        heapq.heappush(h, (a[0] + b[0], a[1] + b[1]))
    return ln
c = cnt.copy()
floor = cnt.sum() / 300
while True:
    ln = lengths(np.maximum(c, floor))
    if ln.max() <= 8:
        break
    floor *= 1.5
# canonical code, LSB-first packing
order = sorted(range(16), key=lambda i: (ln[i], i))
code = np.zeros(16, np.uint32)
cur = 0
prev = ln[order[0]]
for i in order:
    cur <<= (ln[i] - prev)
    prev = ln[i]
    code[i] = cur
    cur += 1
rev = np.array([int(format(code[i], f"0{ln[i]}b")[::-1], 2) for i in range(16)], np.uint32)
p = cnt / cnt.sum()
H = -(p[p > 0] * np.log2(p[p > 0])).sum()
avg = (p * ln).sum()
print(f"entropy {H:.3f}  huffman avg {avg:.3f} bits  lengths {ln.tolist()}")
bits = ln[nib].astype(np.int64).reshape(S, L)
off = np.cumsum(bits, 1) - bits
tot = bits.sum(1)
W = int((tot.max() + 31) // 32) + 2
words = np.zeros((W, S), np.uint64)
pos = off.reshape(-1)
sidx = np.repeat(np.arange(S), L)
val = (rev[nib].astype(np.uint64) << (pos & 31).astype(np.uint64))
np.add.at(words, ((pos >> 5), sidx), val & np.uint64(0xffffffff))
np.add.at(words, ((pos >> 5) + 1, sidx), val >> np.uint64(32))
words = words.astype(np.uint32)
print(f"streams {S} x {L} weights; words/stream max {W} (mean {tot.mean()/32:.1f}) -> padding overhead {(W*32/tot.mean()-1)*100:.1f} %")
# one-symbol LUT (8 bit peek): entry = len<<4 | sym
lut1 = np.zeros(256, np.uint16)
sym_of = {}
for i in range(16):
    for t in range(256):
        if (t & ((1 << ln[i]) - 1)) == rev[i]:
            lut1[t] = (ln[i] << 4) | i
# two-symbol LUT (11 bit peek): s1 | s2<<4 | len<<8 | cnt<<12
lut2 = np.zeros(2048, np.uint16)
for t in range(2048):
    e = lut1[t & 255]
    l1 = int(e) >> 4
    s1 = int(e) & 15
    rest = t >> l1
    ent = s1 | (l1 << 8) | (1 << 12)
    if l1 < 11:
        e2 = lut1[rest & 255]
        l2 = int(e2) >> 4
        if l1 + l2 <= 11:
            ent = s1 | ((int(e2) & 15) << 4) | ((l1 + l2) << 8) | (2 << 12)
    lut2[t] = ent
packed = np.zeros(n // 8, np.uint32)                      # 4-bit baseline, same stream layout: word j of stream s at [j*S+s]
nb = nib.reshape(S, L // 8, 8).astype(np.uint32)
pw = np.zeros((L // 8, S), np.uint32)
for i in range(8):
    pw |= (nb[:, :, i].T << (4 * i))
with open("data.bin", "wb") as f:
    np.array([S, L, W], np.int32).tofile(f)
    lut1.tofile(f)
    lut2.tofile(f)
    words.tofile(f)
    pw.tofile(f)
    np.array([avg], np.float64).tofile(f)
# reference sum of (nib-8) over each stream for correctness
np.save("ref.npy", (nib.reshape(S, L).astype(np.int64) - 8).sum(1))
