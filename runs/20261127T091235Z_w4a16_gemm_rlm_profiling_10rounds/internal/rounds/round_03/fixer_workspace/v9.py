
import random
rng = random.Random(11)
expected = [2 * sum(x[8*j + t] * (codes[8*j + t] - 8) for t in range(8)) for j in range(8)]
EVEN = [8*(7-s) + 2*m for s in range(8) for m in range(4)]
ODD = [8*(7-s) + 2*m + 1 for s in range(8) for m in range(4)]

def code5(c):
    return 2 * c
def dp4a_u(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r & 0xFFFFFFFF
def dword_ev(grp):            # group g = (s, m-half): 4 even codes of s, m = 4g'..4g'+3  -> 4 dwords
    pass

# dword s holds, in bytes 0..3, the odd bits of s; bytes 4..7 are unused now: put EVEN 5-bit values there
def ev_dword(s, h):           # h = 0..1 -> bytes 4h..4h+3 hold evw(s, 4h+..)
    v = 0
    for m in range(4):
        v |= code5(codes[evw(s, 4*h + m)]) << (8*m)
    return v
def od_dword(s, h):
    v = 0
    for m in range(4):
        v |= (code5(codes[odw(s, 4*h + m)]) & 1) << (8*m)
    return v

ok = True
for g in range(8):            # one dword = 4 even codes + 4 odd bits, i.e. 8 weights of one word
    s = g >> 2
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
        print("mismatch", g, tot, expected[j])
print("identity ok:", ok)
