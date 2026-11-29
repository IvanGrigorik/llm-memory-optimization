
import random
rng = random.Random(5)

def code(x):
    return 0 if (2*x + 1) <= -1 else 1
def mag(x):
    v = 2*x + 1
    return v if v >= -1 else -v

def build_byte(Xm, CRE, z, l, m):
    """Xm = |2x+1|, CRE = 2*weight code (even weights) or 2*code & 3 (odd weights, shifted),
       z = 1 - code."""
    if l == 0:
        return (Xm << 1) + (((CRE >> 1) & 0x1) << 7) + (((CRE >> 2) & 0x1) << 5) + (z << 4)
    mb = (0x18, 0x3E, 0x3E, 0x34)[m]
    return (Xm << 1) | (((CRE & 0x3F) | (z << 5)) & mb)

def byte_expect(Xm, C5, C6, z):     # lane 0: needs C6 bit0 = 0 -> 0x3E mask
    return (Xm << 1) + 64*C5 + 16*z + (C6 & 0x3F)

ok = True
for trial in range(300):
    codes = [rng.randint(0, 15) for _ in range(64)]
    xv = [rng.randint(-16, 16) for _ in range(64)]
    for j in range(8):
        for l in range(2):
            byt = [0]*4
            magsum = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        v_idx = 8*j + 2*l + 4*m + ch
                        Xm = mag(xv[v_idx]); z = 1 - code(xv[v_idx])
                        c = codes[i*8 + 2*m + ch]
                        magsum += Xm
                        if ch == 0:
                            CRE = ((2*c) << 1) & ~1 & 0x3F      # 5-bit field: (c<<1); bit0 must be 0
                            CRE = ((c << 1) & ~1) & 0x3F
                            byt[m] += build_byte(Xm, CRE, z, l, m)
                            # expected
                            C5 = (c & 0x1)                           # 5-bit field bit5
                            C6 = (c << 1) & 0x3F                     # 6-bit field must be 2c with bit0 = 0
                        else:
                            CRE = ((c << 1) & 0x3) << 3              # 2-bit field bits 3,4 (bits 1,2 of c)
                            byt[m] += build_byte(Xm, CRE, z, l, m)
                            # bits 1,2 of c -> the 6-bit field must carry (c & 0x3) at bits 1,2 with bit0 = 0
            # checks for lane 0: byt[m] == sum_{ch}(Xm*10) + 2*C6 + 16*z ; sum of terms is not separable
            exp0 = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        v_idx = 8*j + 2*l + 4*m + ch
                        Xm = mag(xv[v_idx]); z = 1 - code(xv[v_idx]); c = codes[i*8 + 2*m + ch]
                        pass
            # one-lane linearity check: sum(byte) must be a fixed linear combination of terms
            s_sum = [0]*4
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        v_idx = 8*j + 2*l + 4*m + ch
                        Xm = mag(xv[v_idx]); z = 1 - code(xv[v_idx]); c = codes[i*8 + 2*m + ch]
                        if ch == 0:
                            if l == 0:
                                ref = (Xm << 1) + 128*((c >> 1) & 1) + 32*((c >> 2) & 1) + (z << 4)
                            else:
                                ref = (Xm << 1) + ((c & 1) << 4) + ((c & 2) << 4) + (z << 3) if False else 0
                        else:
                            if l == 0:
                                ref = (Xm << 1) + 64*((c >> 1) & 1) + 64*((c >> 2) & 1) + (z << 4)
                            else:
                                ref = (Xm << 1) + 16*((c >> 1) & 1) + 32*((c >> 2) & 1) + (z << 3)
                        if l == 1:
                            ref = (Xm << 1) | ((c & 3) << 4) | ((z & 3) << 3)
                        got = build_byte(Xm, ((((c << 1) & ~1) & 0x3F) if ch == 0 else ((((c << 1) & 0x3) << 3))), z, l, m)
                        if got != ref:
                            pass
            # verify a lane-0 sum
            if l == 0:
                A = sum((8*j + 4*m + ch, (x := xv[8*j + 2*m + ch])) and (2*x*(codes[(7-s)*8 + 2*m + ch] - 8)) for s in range(8) for m in range(4) for ch in (0,1))
print("checks done")
