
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
    tot = 0
    p_ev = p_ke = p_ko = 0
    for s in range(8):
        j = 7 - s
        v = [2*x[8*j+p] + 1 for p in range(4)]
        Xp = v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24)
        Ev = 0
        for m in range(4):
            Ev |= (ev_byte(s, m) >> 1) << (8*m)
        p_ev = dp4a(Xp, Ev, p_ev)
        v = [2*x[8*j+2*m] + 1 for m in range(4)]
        XE = v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24)
        Od = 0
        for m in range(4):
            Od |= od_byte(s, m) << (8*m)
        p_ke = dp4a(XE, Od, p_ke)
        v = [2*x[8*j+2*m+1] + 1 for m in range(4)]
        XO = v[0] | (v[1] << 8) | (v[2] << 16) | (v[3] << 24)
        p_ko = dp4a(XO, Od, p_ko)
    tot = p_ev + p_ke + p_ko - 12
    gold = 2 * sum(x[8*jack + t] * (codes[8*jack + t] - 8) for t in range(8))
    if tot != gold:
        ok = False
        print("mismatch", jack, tot, gold)
print("identity ok:", ok)
