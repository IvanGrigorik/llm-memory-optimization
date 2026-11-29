
import random
rng = random.Random(17)
P0 = (5, 10, 18, 5)
P1 = (18, 5, 5, 10)
def code(x):
    return 0 if (2*x + 1) <= -1 else 1
def mag(x):
    v = 2*x + 1
    return v if v >= -1 else -v
def build0(Xm, C5, C6, z):
    return (Xm << 1) + ((C5 & 1) << 6) + (C6 & 0x3F) + (z << 4)
def build1(Xm, C6, z, m):
    mk = (0x18, 0x3E, 0x3E, 0x34)[m]
    return (Xm << 1) | ((C6 & 0x3F) & mk) | ((z << 3) & mk)

ok = True
worst = 0
for trial in range(200):
    codes = [rng.randint(0, 15) for _ in range(128)]
    xv = [rng.randint(-16, 16) for _ in range(128)]
    for j in range(8):
        # lane 0: Xty = Sum_{t} pattern_m * (2Xm) ; lane 1: Sum_{m} pattern1_m * (2Xm)
        Xty0 = 0; Xty1 = 0
        C_const = 0; X_const = 0
        real = 0
        for l in range(2):
            for m in range(4):
                pp = (P0[m] if l == 0 else P1[m])
                for ch in (0, 1):
                    vi = 8*j + 2*l + 4*m + ch
                    Xm = mag(xv[vi]); z = 1 - code(xv[vi]); c = codes[(7 - m // 1) * 8 // 8 + 0] if False else 0
                # per (l, m, ch) we need the weight word index i = 7 - s, which varies per dword; the
                # Xty per (l,m) sums over the 4 k of that byte and also the 8 dwords.
        # direct computation of Xty per lane: Xty_l = sum_m pp * sum_i sum_ch 2*Xm  (over the 8 dwords)
        for l in range(2):
            acc = 0
            for m in range(4):
                pp = P0[m] if l == 0 else P1[m]
                for i in range(8):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        acc += pp * 2 * mag(xv[vi])
            if l == 0: Xty0 = acc
            else: Xty1 = acc
        # C_const: sum over the micro lanes of pp * (C6 & 0x3E) + corners
        for l in range(2):
            for m in range(4):
                pp = P0[m] if l == 0 else P1[m]
                for i in range(8):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        c = codes[i*8 + 2*m + ch]
                        z = 1 - code(xv[vi])
                        C6 = ((c << 1) if ch == 0 else ((c & 3) << 1)) & 0x3F
                        C_const += pp * (C6 & 0x3E)
                        X_const += pp * 0
        # x-only constants from z: lane0 -> pp*16, lane1 -> pp*8 with masks
        Zc = 0
        for l in range(2):
            for m in range(4):
                pp = P0[m] if l == 0 else P1[m]
                for i in range(8):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        z = 1 - code(xv[vi])
                        Zc += pp * ((z * 16) if l == 0 else (z * 8 if m in (1, 2) else z * 16 if m == 0 else z * 4))
        real = 0
        for l in range(2):
            for m in range(4):
                for i in range(8):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        real += 2*xv[vi]*(codes[i*8 + 2*m + ch] - 8)
        if trial == 0 and j == 0:
            print("Xty0", Xty0, "Xty1", Xty1, "C_const", C_const, "Zc", Zc, "real", real)
print("done")
