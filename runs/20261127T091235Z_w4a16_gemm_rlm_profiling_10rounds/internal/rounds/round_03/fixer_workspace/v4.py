
import random
rng = random.Random(11)
codes = [rng.randint(0, 15) for _ in range(128)]   # weight codes of ONE step (128 weights)
x = [rng.randint(-16, 16) for _ in range(128)]     # x values of ONE step, 1/16 grid

def dp4a(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r

def ev_byte(s, m):     # 5-bit value of even weight 8*(7-s)+2m
    return 2 * codes[8*(7-s) + 2*m]
def od_byte(s, m):     # bit0 of 2*code of odd weight 8*(7-s)+2m+1
    return (2 * codes[8*(7-s) + 2*m + 1]) & 1

ok = True
for jack in range(0, 8):
    tot = 0
    for s in range(8):
        j = 7 - s
        Xq = sum((2*x[8*j + p] + 1) << (8*p) for p in range(4))
        Ev = sum((ev_byte(s, m) >> 1) << (8*m) for m in range(4))
        tot += dp4a(Xq, Ev) - 4
        Od = sum(od_byte(s, m) << (8*m) for m in range(4))
        XE = sum((2*x[8*j + 2*m] + 1) << (8*m) for m in range(4))
        XO = sum((2*x[8*j + 2*m + 1] + 1) << (8*m) for m in range(4))
        tot += dp4a(XE, Od) - 4
        tot += dp4a(XO, Od) - 4
    half = 2 * sum(x[8*jack + t] * (codes[8*jack + t] - 8) for t in range(8))
    if tot != half:
        ok = False
        print("mismatch", jack, tot, half)
print("identity ok:", ok)
