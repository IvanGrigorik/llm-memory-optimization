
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

# coefficient model: s_lin = SUM_{weights} [ A_w * x_real_term + B_w * Xm ] + C * magsum + D * corner
ok = True
worst = 0
for trial in range(200):
    codes = [rng.randint(0, 15) for _ in range(128)]
    xv = [rng.randint(-16, 16) for _ in range(128)]
    for j in range(8):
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
        # analytic: every weight is multiplied by exactly one pattern coefficient pair, so
        #   s_lin = 45 * sum(Xm) + sum(pp*(c<<1)) + 16*corner_l0 + 8*corner_l1
        magsum = 0; cterm = 0; corn = 0
        for l in range(2):
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    pp = P[l][m]
                    for ch in (0, 1):
                        vi = 8 * j + 2 * l + 4 * m + ch
                        Xm = mag(xv[vi]); z = 1 - code(xv[vi]); c = codes[i * 8 + 2 * m + ch]
                        magsum += pp * Xm
                        cterm += pp * ((c << 1) if ch == 0 else ((c & 3) << 1))
                        corn += pp * z * (16 if l == 0 else 8)
        pred = 2 * magsum + cterm + corn
        if pred != s_lin:
            ok = False
            print("model mismatch", j, pred - s_lin)
        # real part
        real = 0
        for l in range(2):
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        vi = 8 * j + 2 * l + 4 * m + ch
                        real += 2 * xv[vi] * (codes[i * 8 + 2 * m + ch] - 8)
        worst = max(worst, abs(s_lin - real))
print("model ok:", ok)
