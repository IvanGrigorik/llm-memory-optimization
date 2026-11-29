
import random
def emulate(rows, n, k, splitK, BN=128, BM=8, NWARP=8, KC=32, BKC=128, seed=5):
    random.seed(seed)
    q = [[random.randint(0,15) for _ in range(k)] for _ in range(n)]
    s = [[random.choice([1,0.5,0.25,0.125]) for _ in range(k//128)] for _ in range(n)]
    x = [[random.randint(-16,16)/16 for _ in range(k)] for _ in range(rows)]
    out = [[0.0]*n for _ in range(rows)]
    nchunk = k//BKC
    def KCOL(ql, kv):
        return (((kv//4)%16) - 4*ql) % 16
    def KW(ql, kv):
        return (((kv - (4*ql*32 + 4*(ql//8))) % 128)//32)*16 + (ql%8)
    for tile in range((n+BN-1)//BN):
      for gy in range(splitK):
        acc = {}
        for warp in range(NWARP):
          for lane in range(32):
            cg = lane>>3; la = lane&7; ql = lane&3
            acc[(warp,lane)] = [[0.0]*4 for _ in range(BM)]
            for cnode in range(nchunk):
                node0 = (gy*nchunk + cnode)*NWARP + warp
                kend = (gy+1)*nchunk*NWARP*KC
                sw = {}
                for v in range(-1, 4):
                    nd = node0 + v
                    slot = (nd*KC - ql*4) // 128
                    globalc = (slot*(NWARP//4) + warp//4 + 4*(ql//8) + KW(ql, nd*KC)) % 16 + cg*32 + la*4
                    if globalc >= BN: continue
                    sc = s[tile*BN + globalc][(nd*KC)//128]
                    w = q[tile*BN + globalc][nd]
                    for j in range(4):
                        e = KCOL(ql, nd*KC + 4*j)
                        sw[e] = [(((w>>(4*c))&15)-8)*sc for c in range(4)]
                ro = ((warp*32+lane)*4) >> 7
                for kv in range(node0*KC - ql*4, kend, 4):
                    e = (KCOL(ql, kv) if 0 <= KCOL(ql, kv) < 16 else 0) // 4 * 4 + ql
                    xv = x[ro][kv:kv+4] if (ro < rows and 0 <= kv < k) else [0.0]*4
                    if e not in sw: 
                        print("MISS", warp, lane, ql, cnode, node0, kv, e, sorted(sw)); raise SystemExit
                    for c in range(4): acc[(warp,lane)][ro][c] += xv[c]*sw[e][c]
                    ro ^= 1
        part = [[0.0]*BN for _ in range(BM)]
        for warp in range(NWARP):
          for lane in range(32):
            cg = lane>>3; la = lane&7
            grp = (lane>>1)&3; hlf = lane&1
            own = 4*grp+hlf
            partner = acc[(warp, lane^1)][4*grp + ((lane^1)&1)]
            for e in range(4):
                t = acc[(warp,lane)][own][e] + partner[e]
                if hlf == 0: part[2*grp][cg*32+la*4+e] += t
        for rr in range(min(BM,rows)):
            for c in range(BN):
                if tile*BN+c < n: out[rr][tile*BN+c] += part[rr][c]
    ref = [[sum(x[r][kk]*((q[c][kk]-8)*s[c][kk//128]) for kk in range(k)) for c in range(n)] for r in range(rows)]
    return max(abs(out[r][c]-ref[r][c]) for r in range(rows) for c in range(n))
print(emulate(2,256,128,1), emulate(5,256,384,2), emulate(4,512,128,1), emulate(8,256,256,2))
