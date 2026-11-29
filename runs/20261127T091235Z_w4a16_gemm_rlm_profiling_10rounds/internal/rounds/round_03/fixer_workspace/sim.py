
import random
random.seed(7)
def dp4a(a,b):
    r=0
    for i in range(4):
        r += ((a>>(8*i))&0xFF) * ((b>>(8*i))&0xFF)
    return r
def dp4a_s(a,b):
    r=0
    for i in range(4):
        aa=(a>>(8*i))&0xFF; bb=(b>>(8*i))&0xFF
        if aa>127: aa-=256
        if bb>127: bb-=256
        r += aa*bb
    return r
def code_ab(v):
    c = v + 16
    return (c & 1) | (((c >> 1) & 15) << 4)
def mbyte(rows, s, i, phase):
    w0 = rows[s]; w1 = rows[s+1]
    if phase == 0:
        j = i & 7
        return ((w0 >> (4*j)) & 0xF) | ((((w1 >> (4*j)) & 0xF) >> 1) << 4)
    j2 = 3-(i&3); kpar = (i>>2)&1
    sw = 8*j2 + 2*kpar + 1
    return (((w0 >> (4*sw)) & 0xF) << 1) | ((((w1 >> (4*sw)) & 0xF) >> 1) << 5)
nw = 512; k2 = 8
q = [random.getrandbits(32) for _ in range(nw)]
scales = [1.0, 0.5, 0.25, 0.125]
xv = [random.randint(-16,16) for _ in range(128)]
MAT = [[q[k2 + s*8 + t] if k2 + s*8 + t < nw else q[nw-1] for t in range(9)] for s in range(8)]
Xr = [sum(code_ab(xv[r*4+t])<<(8*t) for t in range(4)) for r in range(16)]
pp = [0]*64
for s in range(8):
    for i in range(64):
        mv = mbyte(MAT[s], s, i, 0 if i < 32 else 1)
        rl = i & 15
        pp[rl*4 + s] += dp4a(Xr[rl], mv)
res = []
for r in range(16):
    rl = r//2
    sh = ((rl%4)*8) + ((rl//4)%2)
    res.append(sum(dp4a_s(pp[rl*4+s], 0x0F0F0F0F << sh) for s in range(8)))
ref = []
for r in range(16):
    tot = 0
    for kk in range(128):
        a = k2 + kk//8
        nib = (q[a]>>(4*(kk%8)))&15
        tot += xv[kk]*((nib-8)*scales[(k2*8+kk)//128])
    ref.append(tot)
print("max diff", max(abs(res[r]-ref[r]) for r in range(16)))
print(res[:4]); print(ref[:4])
