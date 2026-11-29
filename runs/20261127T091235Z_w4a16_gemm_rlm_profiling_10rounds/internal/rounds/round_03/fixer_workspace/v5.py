
import random
rng = random.Random(11)
codes = [rng.randint(0, 15) for _ in range(128)]
x = [rng.randint(-16, 16) for _ in range(128)]
nib = [rng.randrange(8) for _ in range(128)]   # arbitrary nibble indices; identity must not depend on them

def dp4a(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r
signed = lambda v: v - 256 if v > 127 else v

def ev_byte(s, m):
    return 2 * codes[8*(7-s) + 2*m]
def od_byte(s, m):
    return (2 * codes[8*(7-s) + 2*m + 1]) & 1

ok = True
for jack in range(8):
    tot = 0
    for s in range(8):
        j = 7 - s
        G = [g for g in range(8) if nib[8*j+g] == jack]
        Xp = sum((2*x[8*j+g] + 1) << (8*i) for i, g in enumerate(G))
        Ev = sum((ev_byte(s, m) >> 1) << (8*m) for m in range(4))
        tot += dp4a(Xp, Ev) - len(G)
        Od = sum(od_byte(s, m) << (8*m) for m in range(4))
        XE = sum((2*x[8*j+2*m] + 1) << (8*m) for m in range(4))
        XO = sum((2*x[8*j+2*m+1] + 1) << (8*m) for m in range(4))
        tot += dp4a(XE, Od) - 4
        tot += dp4a(XO, Od) - 4
    half = 2 * sum(x[8*jack + t] * (codes[8*jack + t] - 8) for t in range(8))
    if tot != half:
        ok = False
        print("mismatch", jack, tot, half)
print("identity ok:", ok)
