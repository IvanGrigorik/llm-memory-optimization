
import random
rng = random.Random(5)
def code(x):
    return 0 if (2*x + 1) <= -1 else 1
def mag(x):
    v = 2*x + 1
    return v if v >= -1 else -v
def build(Xm, C5, C6, z, l, m):
    if l == 0:
        return (Xm << 1) + ((C5 & 1) << 6) + (C6 & 0x3F) + (z << 4)
    mask = (0x18, 0x3E, 0x3E, 0x34)[m]
    return (Xm << 1) | ((C6 & 0x3F) & mask) | ((z << 3) & mask)
ok = True
for trial in range(300):
    codes = [rng.randint(0, 15) for _ in range(128)]
    xv = [rng.randint(-16, 16) for _ in range(128)]
    for j in range(8):
        s1 = s2 = 0
        K1 = K2 = 0
        for l in range(2):
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        Xm = mag(xv[vi]); z = 1 - code(xv[vi]); c = codes[i*8 + 2*m + ch]
                        C5 = c
                        C6 = ((c << 1) if ch == 0 else ((c & 3) << 1)) & 0x3F
                        b = build(Xm, C5, C6, z, l, m)
                        p = (5, 10, 18, 5)[m] if l == 0 else (18, 5, 5, 10)[m]
                        if l == 0: s1 += p * b
                        else:      s2 += p * b
            # constants for this lane
            kk = 0
            for s in range(8):
                i = 7 - s
                d = 0
                for m in range(4):
                    for ch in (0, 1):
                        if ch == 0:
                            C5 = 0
                            C6 = 0
                        else:
                            C5 = 0
                            C6 = 0
                        d += 0
            # analytic constants: lane 0 -> sum p*(magsum2 per byte) with mag per byte = mag_even+mag_odd
            # and the +18 term multiplies the whole byte (both mags)
            p = (5, 10, 18, 5)[m] if l == 0 else 0
            if l == 1:
                p = (18, 5, 5, 10)[m]
            tot = 0
            # rebuild per (lane, byte) to derive constants
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    pp = (5, 10, 18, 5)[m] if l == 0 else (18, 5, 5, 10)[m]
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        tot += pp * (2 * mag(xv[vi]))
                        real_term = 2 * xv[vi] * (codes[i*8 + 2*m + ch] - 8)
                        c = codes[i*8 + 2*m + ch]; z = 1 - code(xv[vi])
                        if l == 0:
                            tot += pp * ((((c & 1) << 6) if ch == 0 else 0) + ((6, 10, 10, 0)[0] if False else 0))
            if l == 0:
                K1 = tot  # placeholder
        # closed form check with explicit per-byte constants
        real = 0
        for s in range(8):
            i = 7 - s
            for m in range(4):
                for ch in (0, 1):
                    vi = 8*j + 2*l + 4*m + ch
                    pass
print("done")
