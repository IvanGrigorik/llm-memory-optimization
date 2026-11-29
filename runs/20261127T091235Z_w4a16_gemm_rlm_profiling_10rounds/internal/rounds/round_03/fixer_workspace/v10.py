
import random
rng = random.Random(11)
codes = [rng.randint(0, 15) for _ in range(128)]
x = [rng.randint(-16, 16) for _ in range(128)]
expected = [2 * sum(x[8*j + t] * (codes[8*j + t] - 8) for t in range(8)) for j in range(8)]

def code5(c):
    return 2 * c
def dp4a_u(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r
def evw(s, m):
    return 8*(7-s) + 2*m
def odw(s, m):
    return 8*(7-s) + 2*m + 1
def ev_dword(s, h):
    return sum(code5(codes[evw(s, 4*h + m)]) << (8*m) for m in range(4))
def od_dword(s, h):
    return sum((code5(codes[odw(s, 4*h + m)]) & 1) << (8*m) for m in range(4))

ok = True
for s in range(8):
    j = 7 - s
    p_ev = p_ke = p_ko = 0
    for h in range(2):
        Xq = sum((2*x[8*j + 4*h + p] + 1) << (8*p) for p in range(4))
        p_ev = dp4a_u(Xq, ev_dword(s, h), p_ev) - 4
        XE = sum((2*x[8*j + 2*(4*h + m)] + 1) << (8*m) for m in range(4))
        XO = sum((2*x[8*j + 2*(4*h + m) + 1] + 1) << (8*m) for m in range(4))
        Od = od_dword(s, h)
        p_ke = dp4a_u(XE, Od, p_ke) - 4
        p_ko = dp4a_u(XO, Od, p_ko) - 4
    tot = p_ev + p_ke + p_ko
    if tot != expected[j]:
        ok = False
        print("mismatch", s, tot, expected[j])
    # also check code 000 -> 1 while x -> 0 (x = -1/2)
print("identity ok:", ok)
