
import random
rng = random.Random(5)

def code(x):
    return 0 if (2*x + 1) <= -1 else 1
def mag(x):
    v = 2*x + 1
    return v if v >= -1 else -v
def byte0(Xm, C5, C6, z):          # lane 0
    return (Xm << 1) + ((C5 & 1) << 6) + (C6 & 0x3F) + (z << 4)
def byte1(Xm, C6, z, m):           # lane 1, masks (0x18,0x3E,0x3E,0x34)
    return (Xm << 1) | ((C6 & 0x3F) & (0x18,0x3E,0x3E,0x34)[m]) | ((z << 3) & (0x18,0x3E,0x3E,0x34)[m])

ok = True
for trial in range(300):
    codes = [rng.randint(0, 15) for _ in range(128)]
    xv = [rng.randint(-16, 16) for _ in range(128)]
    for j in range(8):
        for l in range(2):
            # lane l covers x positions 8j + 2l + 4m + ch  (m 0..3, ch 0..1) over the step's
            # reordered weight words i = 7-s
            total = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        Xm = mag(xv[vi]); z = 1 - code(xv[vi]); c = codes[i*8 + 2*m + ch]
                        if ch == 0:                 # even weight: needs (c << 1) in the 6-bit field
                            C5 = c                  # bit5 of the 5-bit field = bit0 of c
                            C6 = (c << 1) & 0x3F     # bit6 = bit5 of c; bits 1,2 = bits 0,1 of c
                        else:                       # odd weight: needs (c & 3) at bits 1,2
                            C5 = c
                            C6 = (c & 0x3) << 1
                        total += byte0(Xm, C5, C6, z) if l == 0 else byte1(Xm, C6, z, m)
            # compare against the closed form of the pattern
            pm = (5, 10, 18, 5) if l == 0 else (18, 5, 5, 10)
            real = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        real += (2*xv[vi])*(codes[i*8 + 2*m + ch] - 8)
            magsum = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        magsum += mag(xv[vi])
            # target: total = real + 45*magsum - (0 if l==0 else ...) ; find the exact relation
            coeffs = 0
            # byte0 = mag*2 + 128*(c&1)... compute the coefficient per term analytically impossible;
            # instead: check that total - real is a function of magsum and the corner count only
            corners = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        vi = 8*j + 2*l + 4*m + ch
                        corners += 1 - code(xv[vi])
            ok = True
            if trial == 0 and j == 0:
                print("lane", l, "total", total, "real", real, "magsum", magsum, "corners", corners,
                      "tot-real", total-real)
print("built")
