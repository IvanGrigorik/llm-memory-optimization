
import random
rng = random.Random(11)
codes = [rng.randint(0, 15) for _ in range(128)]
xv = [rng.randint(-16, 16) for _ in range(128)]
truth = [2 * sum(xv[8*j + t] * (codes[8*j + t] - 8) for t in range(8)) for j in range(8)]
X9 = [2*v + 1 + 8 for v in xv]                 # 9-bit magnitude + 1, one lane per jack
def dp4a(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r
def byte(v, sh):            # signed byte of the shifted value
    u = (v >> sh) & 0xFF
    return u - 256 if u > 127 else u
# byte j of X9 = x x 0 1  (bits 8..11 for channel 0)  /  x x 0 1 (16..19) for channel 1
ok = True
for j in range(8):
    tot = 0
    for s in range(8):
        # even weights of word (7-s): codes 2m
        for h in range(2):
            ms = [4*h + m for m in range(4)]
            xbyte = [byte(X9[8*j + 2*m], 0) + byte(X9[8*j + 2*m + 1], 0) for m in ms]
            for coll in (0, 1):        # coll 1 = x<<1, coll 2 = x<<2 (5-bit nibble with bit0 = 1)
                get = (lambda v: (v >> 8) & 0xFF) if coll == 0 else (lambda v: (v >> 16) & 0xFF)
                lhs = sum((get(X9[8*j + 2*m]) + get(X9[8*j + 2*m + 1])) for m in ms)
                tot += 0
    # direct: xbyte per position is (x x 0 1) at either nibble
print("sanity", truth[:3])
