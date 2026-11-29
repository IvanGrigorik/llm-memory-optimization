
import random
rng = random.Random(11)
codes = [rng.randint(0, 15) for _ in range(128)]
x = [rng.randint(-16, 16) for _ in range(128)]
expected = [2 * sum(x[8*j + t] * (codes[8*j + t] - 8) for t in range(8)) for j in range(8)]

def code5(c):
    return 2 * c
def dp4a(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r

# pixel bytes: even half = 5-bit value 2*code of even weight 8*(7-s)+2m   (dword byte 8+m)
#              odd half  = bit0 of 2*code of odd weight 8*(7-s)+2m+1        (dword byte m)
def evw(s, m):    # even weight index inside the step
    return 8*(7-s) + 2*m
def odw(s, m):
    return 8*(7-s) + 2*m + 1

ok = True
for j in range(8):
    p_ev = p_ke = p_ko = 0
    for s in range(8):
        # this j contributes to word slot s: turned into j' = 7-s in the pixel
        Xp = sum((2*x[8*j + p] + 1) << (8*p) for p in range(4))
        Ev = sum(code5(codes[evw(s, m)]) << (8*m) for m in range(4))   # full 5-bit value
        p_ev = dp4a(Xp, Ev, p_ev) - 4                                  # bit0 trick per byte
        Od = sum((code5(codes[odw(s, m)]) & 1) << (8*m) for m in range(4))
        p_ke = dp4a(Xp, Od, p_ke) - 4
        p_ko = dp4a(Xp, Od, p_ko) - 4
    tot = p_ev + p_ke + p_ko
    if tot != expected[j]:
        ok = False
        print("mismatch", j, tot, expected[j])
print("identity ok:", ok)
