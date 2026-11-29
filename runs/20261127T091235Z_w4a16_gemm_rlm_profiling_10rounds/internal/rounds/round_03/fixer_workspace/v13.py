
import random
rng = random.Random(11)
codes = [rng.randint(0, 15) for _ in range(128)]
xv = [rng.randint(-16, 16) for _ in range(128)]
truth = [2 * sum(xv[8*j + t] * (codes[8*j + t] - 8) for t in range(8)) for j in range(8)]
X9 = [2*v + 1 + 8 for v in xv]          # 9-bit two's complement magnitude + 1

def dp4a(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r
def sb(u):
    u &= 0xFF
    return u - 256 if u > 127 else u

def byte_at(v, ch, zero):
    # channel ch (=0,1) nibble of the two-byte field of v; bit0 of the nibble is 1 unless zero flag
    sh = 8 + 4*ch
    nib = (v >> sh) & 0xF
    if zero:
        nib &= 0xE
    else:
        nib |= 0x1
    return (nib << (4 * (ch == 0))) & 0xFF   # 4-bit value in the low nibble of the byte

# lane split: two x per byte -> use two lanes (L0: channel 0, L1: channel 1)
ok = True
for l in range(2):
    for j in range(8):
        p5 = p10 = p185 = 0
        for s in range(8):
            i = 7 - s
            # even weights (codes 2m) live in the 5-bit field of dword i
            v_even_a = [X9[8*j + 2*l + 4*m] for m in range(4)]
            XE = sum(((v & 0xFF) if l == 0 else ((v >> 4) & 0xFF)) << (8*m) for m, v in enumerate(v_even_a))
            C5 = sum((2*codes[8*i + 2*m] & 0x1F) << (8*m) for m in range(4))
            p5 = dp4a(XE, C5, p5)
            v_odd_a = [X9[8*j + 2*l + 4*m + 1] for m in range(4)]
            XO = sum(((v & 0xFF) if l == 0 else ((v >> 4) & 0xFF)) << (8*m) for m, v in enumerate(v_odd_a))
            C10 = sum(((2*codes[8*i + 2*m + 1] & 0x3) << 4) << (8*m) for m in range(4))
            p10 = dp4a(XO, C10, p10)
            C185 = sum(((2*codes[8*i + 2*m + 1] & 0x1) << 7 | (2*codes[8*i + 2*m + 1] & 0x2) << 6 | 5 << 5) << (8*m) for m in range(4))
            p185 = 0
        # lane 0 pattern (5,10,18,5) gives per even byte: sum_real + 18*sum x
        # lane 1 (5,10,5,18) gives per odd byte: sum_real + 184*sum x
        # per odd byte C10 term: sum_real*16
        acc = 45*p5 + p10*0
        # direct gold for this lane's weights: even weights + odd weights of the two channels
        gold = 0
        for s in range(8):
            i = 7 - s
            for m in range(4):
                # even weight 8i + 2m   c = codes[..], w = c-8, x = xv[8j + 2l + 4m]
                gold += xv[8*j + 2*l + 4*m] * (codes[8*i + 2*m] - 8)
                gold += xv[8*j + 2*l + 4*m + 1] * (codes[8*i + 2*m + 1] - 8)
        val5 = 0
        for s in range(8):
            i = 7 - s
            for m in range(4):
                v = X9[8*j + 2*l + 4*m]
                B = (v & 0xFF) if l == 0 else ((v >> 4) & 0xFF)
                val5 += ((2*xv[8*j + 2*l + 4*m] + 1) + 8) * (2*codes[8*i + 2*m] & 0x1F)
        # per odd lane the C10 byte is 2c<<4 -> for j odd 2c<16: (2c-8) + 8 = 2c
        val10 = 0
        for s in range(8):
            i = 7 - s
            for m in range(4):
                v = X9[8*j + 2*l + 4*m + 1]
                B = (v & 0xFF) if l == 0 else ((v >> 4) & 0xFF)
                val10 += B * ((2*codes[8*i + 2*m + 1] & 0x3) << 4)
        # magnitudes of this lane
        mags = 0
        for s in range(8):
            i = 7 - s
            for m in range(4):
                mags += abs(2*xv[8*j + 2*l + 4*m] + 1 + 8)   # both channels share the value
        print("lane", l, "j", j, "gold", gold, "val5", val5, "val10", val10, "magsum", mags)
        if j > 0: break
    break
print("truth", truth[:2])
