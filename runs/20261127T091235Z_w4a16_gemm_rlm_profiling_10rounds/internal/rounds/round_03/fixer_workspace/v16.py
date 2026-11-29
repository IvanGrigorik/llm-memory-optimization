
import random
rng = random.Random(5)
P0 = (5, 10, 18, 5)
P1 = (18, 5, 5, 10)
M1 = (0x3E, 0x3D, 0x3D, 0x0E)     # lane 1 2-bit masks
M1B = (0x18, 0x3E, 0x3E, 0x34)    # lane 1 bits for the -1 corner (+8 per odd corner)
def code(x):
    return 0 if (2*x + 1) <= -1 else 1
def mag(x):
    v = 2*x + 1
    return v if v >= -1 else -v
ok = True
for trial in range(200):
    codes = [rng.randint(0, 15) for _ in range(64)]
    xv = [rng.randint(-16, 16) for _ in range(64)]
    for j in range(8):
        for l in range(2):
            # per-lane real part (over the 64 weights of this lane) and magnitude sum
            real = 0; magsum = 0
            tot = 0
            for s in range(8):
                i = 7 - s
                lanesum = 0
                for m in range(4):
                    for ch in (0, 1):
                        v_idx = 8*j + 2*l + 4*m + ch
                        Xm = mag(xv[v_idx])
                        c = code(xv[v_idx])
                        ce = 2*codes[i*8 + 2*m + ch]
                        magsum += Xm
                        real += (2*xv[v_idx])*(codes[i*8 + 2*m + ch] - 8) if ch else 0
                        if ch == 0:
                            cr = ce
                            b = (Xm << 1) + ((cr << 1) if (cr & (1 << (l + 1))) else (1 if l == 0 else 0))
                        else:
                            cr = ce & 0x3
                            if l == 0:
                                b = (Xm << 1) + ((cr & 0x2) << 1) + ((cr & 0x1) << 7) + (0 if c else 16)
                                extra = 0
                            else:
                                msk = M1[m]; mb = M1B[m]
                                b = (Xm << 1) | ((((cr << 1) & 0x3F) | ((c - 1) & 6)) & msk) | ((1 - c) * mb)
                                extra = 0
                        lanesum += b
                tot += lanesum
            # compare with the expected linear form
            exp = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    for ch in (0, 1):
                        v_idx = 8*j + 2*l + 4*m + ch
                        exp += (2*xv[v_idx])*(codes[i*8 + 2*m + ch] - 8)
            exp2 = 45*magsum - (-1 if l == 0 else 1)*exp if False else None
            # the per-byte multipliers differ per byte, so simply compare tot with the exact sum we build:
            # recompute (byte*multiplier) sum
            s_sum = 0
            for s in range(8):
                i = 7 - s
                for m in range(4):
                    dword = 0
                    for ch in (0, 1):
                        pass
            # direct dword level evaluation:
            tot2 = 0
            for s in range(8):
                i = 7 - s
                d = 0
                for m in range(4):
                    for ch in (0, 1):
                        v_idx = 8*j + 2*l + 4*m + ch
                        Xm = mag(xv[v_idx]); c = code(xv[v_idx]); ce = 2*codes[i*8 + 2*m + ch]
                        if ch == 0:
                            cr = ce
                            b = (Xm << 1) + ((cr << 1) if (cr & (1 << (l + 1))) else (1 if l == 0 else 0))
                        else:
                            cr = ce & 0x3
                            if l == 0:
                                b = (Xm << 1) + ((cr & 0x2) << 1) + ((cr & 0x1) << 7) + (0 if c else 16)
                            else:
                                b = (Xm << 1) | ((((cr << 1) & 0x3F) | ((c - 1) & 6)) & M1[m]) | ((1 - c) * M1B[m])
                        d += b << (8*m)
                for m in range(4):
                    byte = (d >> (8*m)) & 0xFF
                    # expected byte value from the intended formula (lane0 even: mag*5 + 18*other)
                    pm = P0[m] if l == 0 else P1[m]
                    tot2 += pm * byte
            checksum = tot2
            # analytic: sum over bytes of pm*(byte) must equal sum over weights of 2*x*w for ch with pm=5 plus ...
            if trial == 0 and j == 0:
                print("lane", l, "j", j, "byte-sum-form", checksum)
                print("magsum", magsum, "real-even", real)
print("done")
