
import random
rng = random.Random(11)
codes = [rng.randint(0, 15) for _ in range(128)]
x = [rng.randint(-16, 16) for _ in range(128)]

def dp4a(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r
def ev_byte(s, m):
    return 2 * codes[8*(7-s) + 2*m]
def od_byte(s, m):
    return (2 * codes[8*(7-s) + 2*m + 1]) & 1

ok = True
for jack in range(8):
    p_ev = p_ke = p_ko = 0
    for s in range(8):
        j = 7 - s
        Xp = sum((2*x[8*j+p] + 1) << (8*p) for p in range(4))
        Ev = sum((ev_byte(s, m) >> 1) << (8*m) for m in range(4))
        p_ev = dp4a(Xp, Ev, p_ev)
        XE = sum((2*x[8*j+2*m] + 1) << (8*m) for m in range(4))
        Od = sum((od_byte(s, m) << (8*m)) for m in range(4))
        p_ke = dp4a(XE, Od, p_ke)
        XO = sum((2*x[8*j+2*m+1] + 1) << (8*m) for m in range(4))
        p_ko = dp4a(XO, Od, p_ko)
    tot = p_ev + p_ke + p_ko - 12
    gold = 2 * sum(x[8*jack + t] * (codes[8*jack + t] - 8) for t in range(8))
    if tot != gold:
        ok = False
        print("mismatch", jack, tot, gold, p_ev, p_ke, p_ko)
print("identity ok:", ok)
