
import random
random.seed(3)

def dp4a(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r

def code5(c):          # weight code 0..15 -> 5-bit value, bit0 clear
    return 2*c

def px_ev(s, m):       # 5-bit value of even weight 8*(7-s)+2m of a step: byte 8+m of dword s
    return code5(codes[8*(7-s) + 2*m])
def px_od(s, m):       # one bit (bit0) of odd weight 8*(7-s)+2m+1: byte m of dword s
    return code5(codes[8*(7-s) + 2*m + 1]) & 1

# per-row-pair dp4a products for one step
ok = True
for r in range(8):
    for jack in range(8):
        Xp = sum(x5[r*8+jack+p] << (8*p) for p in range(4))
        # row 2r: bytes from the even half (word jack) applying the bit0 trick per byte
        y = sum(((codes[jack*8+jack2] - 8) * x[r*8+jack2]) for jack2 in range(8))
        for s in range(8):
            j = 7 - s
            Ev = sum(((px_ev(s, m) >> 1) << (8*m)) for m in range(4))   # 4 even codes of word j
            Od = sum(((px_od(s, m)) << (8*m)) for m in range(4))        # 4 odd codes of word j
            Pe = dp4a(Xp, Ev) - 8 * (Ev & 0x0F0F0F0F) * 0  # subtract 8*sum of 4 codes:
            # bit0 trick per byte: (2x+1)*(2c) - 1 = 2*x*w  -> sum = 2*sum x*w
            Pe = dp4a(Xp, Ev) - 4      # 4 bytes -> subtract 4
            tt = 0
            for i in range(4):
                aa = (Xp >> (8*i)) & 0xFF
                aa = aa - 256 if aa > 127 else aa
                bb = (Ev >> (8*i)) & 0xFF
                tt += aa*bb
        # just check the plain identity
        tot = 0
        for s in range(8):
            j = 7 - s
            Ev = sum(((px_ev(s, m) >> 1) << (8*m)) for m in range(4))
            Xq = sum(x5[r*8+j+p] << (8*p) for p in range(4))
            tot += (dp4a(Xq, Ev) - 4)          # = 2*sum_{4 even weights} x*w   (bit0 trick)
            Od = sum((px_od(s, m) << (8*m)) for m in range(4))
            XE = sum(x5[r*8+j+2*m] << (8*m) for m in range(4))
            XO = sum(x5[r*8+j+2*m+1] << (8*m) for m in range(4))
            q = dp4a(XE, Od) - dp4a(0,0,0) - 4
            q = dp4a(XO, Od) - 4
            tot += q
        half = 2 * sum(x[r*8+jack2]*((codes[jack*8+jack2]-8)) for jack2 in range(8))
        if tot != half:
            ok = False
print("identity ok:", ok)
