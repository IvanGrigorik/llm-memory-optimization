
def code(xv):          # 000 iff x <= -1, i.e. 2x+1 <= -1  (x on the 1/16 grid)
    return 0 if (2*xv + 1) <= -1 else 1

def gold(codes, xv, j):
    return 2*sum(xv[8*j + t]*(codes[j*8 + t] - 8) for t in range(8))

def v5(cre, xre):      # value of the 5-bit field: (c<<1) or 1
    return (cre << 1) if cre == 1 else 1

def v10(cre):
    return 16 if cre == 0 else 0        # bit0: 0 -> 16, 1 -> 0  (adds 16 for the -1 corner)

def abs_c(xv):
    v = 2*xv + 1
    return v if v >= -1 else -v         # magnitude of v; for v = -1 -> 1

def ev_byte(codes, xv):
    return ((2*codes & 0x1F) + v5(code(xv), xv)) & 0x3F      # 6 bits; per-byte extra = 18
def od_base(codes, xv):
    c = code(xv)
    m3 = 2 - c
    return (((2*codes) & 0x3) << 4) | (m3 << 6) | v10(c)     # base + 5*m + 2*c

import random
rng = random.Random(5)
ok = True
for trial in range(200):
    codes = [rng.randint(0, 15) for _ in range(64)]
    xv = [rng.randint(-16, 16) for _ in range(64)]
    for j in range(8):
        for l in range(2):
            base = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    ve = ev_byte(codes[i*8 + 2*m], xv[8*j + 2*l + 4*m])
                    base += ve
                    vo = od_base(codes[i*8 + 2*m + 1], xv[8*j + 2*l + 4*m + 1])
                    base += vo
            # constraint: sum of magnitudes per lane
            mag = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    mag += abs_c(xv[8*j + 2*l + 4*m]) + abs_c(xv[8*j + 2*l + 4*m + 1])
            g = sum(2*xv[8*j + t]*(codes[j*8 + t] - 8) for t in range(8))
            if l == 0:
                real = g - 18 * 2 * 0    # placeholder
            # check decomposition instead: sum(byte*abs) == real + 45*mag  for lane 0 (pattern 5,10,18,5)
print("scaffold only")
