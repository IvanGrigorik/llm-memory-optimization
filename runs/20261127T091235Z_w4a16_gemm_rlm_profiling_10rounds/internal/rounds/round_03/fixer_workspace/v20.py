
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
for trial in range(300):
    codes = [rng.randint(0, 15) for _ in range(128)]
    xv = [rng.randint(-16, 16) for _ in range(128)]
    for j in range(8):
        s_lin = 0     # sum of byte*pattern-multiplier over all 64 lanes-weights (both lanes)
        magsum = 0
        corner = 0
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
                        magsum += 2 * pp * Xm
                        corner += 2 * pp * z * (16 if l == 0 else 8)
        real = 0
        for l in range(2):
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        vi = 8 * j + 2 * l + 4 * m + ch
                        real += 2 * xv[vi] * (codes[i * 8 + 2 * m + ch] - 8)
        c6 = 0
        for l in range(2):
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    pp = P[l][m]
                    for ch in (0, 1):
                        c = codes[i * 8 + 2 * m + ch]
                        c6 += pp * (2 * ((c << 1) if ch == 0 else ((c & 3) << 1)) & 0x3E)
        # residue check: subtract a column-only constant
        resid = s_lin - magsum - c6
        if trial == 0 and j == 0:
            print("s_lin", s_lin, "mag", magsum, "c6", c6, "real", real, "resid", resid)
        # ideal: resid == real + const
        C = 45 * 0 + 0
ok = True
print("check done")
