
import random
rng = random.Random(17)
P = [(5, 10, 18, 5), (18, 5, 5, 10)]
MASK = (0x18, 0x3E, 0x3E, 0x34)
def code(x):
    return 0 if (2 * x + 1) <= -1 else 1
def mag(x):
    v = 2 * x + 1
    return v if v >= -1 else -v
def build(Xm, C5, C6, z, l, m):
    if l == 0:
        return (Xm << 1) + ((C5 & 1) << 6) + (C6 & 0x3F) + (z << 4)
    mk = MASK[m]
    return (Xm << 1) | ((C6 & 0x3F) & mk) | ((z << 3) & mk)

ok = True
for trial in range(200):
    codes = [rng.randint(0, 15) for _ in range(128)]
    xv = [rng.randint(-16, 16) for _ in range(128)]
    for j in range(8):
        cols = [0]*64
        s_lin = 0
        for l in range(2):
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    pp = P[l][m]
                    for ch in (0, 1):
                        vi = 8 * j + 2 * l + 4 * m + ch
                        Xm = mag(xv[vi]); z = 1 - code(xv[vi]); c = codes[i * 8 + 2 * m + ch]
                        C5 = c
                        C6 = ((c << 1) if ch == 0 else ((c & 3) << 1)) & 0x3F
                        s_lin += pp * build(Xm, C5, C6, z, l, m)
                        cols[4*i + m] += pp * build(Xm, C5, C6, z, l, m)
        # per-column linear model: value = A*(codes) + B*(x) + C (x-only)
        # column 4i+m holds: 4 even weights c_i8+2m, c_(i+1)8+2m (ch0, lanes 0/1) and the two odd ones
        others = 0; same = 0; xs = 0
        for l in range(2):
            for m in range(4):
                pp = P[l][m]
                for ch in (0, 1):
                    vi = 8*j + 2*l + 4*m + ch
                    if ch == 0: others += pp*(codes[8*j + 2*m] - 8)
                    else: same += 0
        # fit: columns should be A_same * (sum of codes) + B * (sum of x) + C
        # build sums per column
        rows = []
        for i in range(8):
            for m in range(4):
                cs = 0; xsum = 0; cnt = 0
                for l in range(2):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        cs += codes[(7-(7-i))*8 + 2*m + ch] if False else codes[i*8 + 2*m + ch]
                        xsum += 2*xv[vi] + 1
                        cnt += 1
                rows.append((cols[4*i+m], cs, xsum, cnt))
        # check cols = alpha*cs + beta*xsum + gamma*(#corners) form: solve using 3 samples
        # simpler: verify cols depends only on (cs, xsum)
        d = {}
        for (v, cs, xs2, cnt) in rows:
            d.setdefault((cs, xs2), set()).add(v)
        if any(len(s) > 1 for s in d.values()):
            ok = False
print("column model ok:", ok)
