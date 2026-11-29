
import random
rng = random.Random(11)

def dp4a(a, b, c=0):
    r = c
    for i in range(4):
        r += ((a >> (8*i)) & 0xFF) * ((b >> (8*i)) & 0xFF)
    return r

def little(u):          # signed byte
    return u - 256 if u > 127 else u

def build_code(xv):     # code c(x), always 000 if x > -1/2 else 001
    return 1 if xv <= -1 else 0

def run(codes, xv, j):
    X = [2*xv[v] + 1 for v in range(128)]
    if any(v < 0 for v in X):
        X = [v - 256 for v in X]
    tot = 0
    for i in range(8):
        s = i >> 2
        h = i & 1
        ms = [4*h + m for m in range(4)]
        # even group
        XE = sum((X[8*j + 2*m] & 0xFF) << (8*m) for m in ms)
        Ev = sum((2*codes[8*(7-s) + 2*m]) << (8*m) for m in ms)
        tot += dp4a(XE, Ev) - 4
        # odd group
        XO = sum((X[8*j + 2*m + 1] & 0xFF) << (8*m) for m in ms)
        Od = sum(((2*codes[8*(7-s) + 2*m + 1]) & 1) << (8*m) for m in ms)
        tot += dp4a(XO, Od) - 4
    # x = -1/8 (code 000) must contribute -w = 8 - c ; encoded 2*0 - 1 = -1 -> stored 0xFF
    zeros = sum(1 for v in range(128) if xv[v] == -2 and False)
    return tot

# split the check by lanes: lane (j, half) and lane (j, other half)
codes = [rng.randint(0, 15) for _ in range(128)]
xv = [rng.randint(-16, 16) for _ in range(128)]      # includes -2 = -1/8 (code 000)
truth = [2 * sum(xv[8*j + t] * (codes[8*j + t] - 8) for t in range(8)) for j in range(8)]
print("truth", truth)
