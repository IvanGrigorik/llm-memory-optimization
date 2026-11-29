
import random
def emulate(rows, n, k, splitK, BN=128, BM=8, NWARP=8, KC=32, BKC=128):
    random.seed(3)
    q = [[random.randint(0,15) for _ in range(k)] for _ in range(n)]
    s = [[random.choice([1,0.5,0.25,0.125]) for _ in range(k//128)] for _ in range(n)]
    x = [[random.randint(-16,16)/16 for _ in range(k)] for _ in range(rows)]
    out = [[0.0]*n for _ in range(rows)]
    nchunk = k//BKC
    for tile in range((n+BN-1)//BN):
      for gy in range(splitK):
        accs = {}
        for warp in range(NWARP):
          for lane in range(32):
            cg = lane>>3; la = lane&7; ql=lane&3
            colw = tile*BN + cg*32+la*4
            acc = [[0.0]*4 for _ in range(BM)]
            for cnode in range(nchunk):
                node0 = (gy*nchunk + cnode)*NWARP + warp
                kend = (gy*nchunk+nchunk)*NWARP*KC
                nodes = [node0+v*NWARP for v in range(4)]
                sc = [s[colw][(nd*KC)//128] for nd in nodes]
                sw = {}
                for v in range(4):
                    qq = q[colw][nodes[v]*KC:(nodes[v]+1)*KC]
                    for j in range(4):
                        sw[(4*v+ql) % 16] = [(qq[4*j+c]-8)*sc[v] for c in range(4)]
                ro = ((warp*32+lane)*4)>>7
                for kk in range(node0*KC - ql*4, kend, 4):
                    kb = kk % 128
                    xv = x[ro][kb:kb+4] if ro < rows else [0.0]*4
                    wv = sw[(kk>>2)&15]
                    for c in range(4): acc[ro][c] += xv[c]*wv[c]
                    ro ^= 1
            accs[(warp,lane)] = acc
        part = [[0.0]*BN for _ in range(BM)]
        for warp in range(NWARP):
          for lane in range(32):
            grp=(lane>>1)&3; hlf=lane&1
            a1 = accs[(warp,lane^1)]; a2 = accs[(warp,lane^2)]
            for e in range(4):
                mine = accs[(warp,lane)][2*grp+hlf][e]
                a = a1[2*grp+((lane^1)&1)][e]
                b = a2[2*((lane^2)>>1&3)+((lane^2)&1)][e]
                t = mine+a+b
                if hlf==0 and grp==0:
                    cg=lane>>3; la=lane&7
                    for r in range(BM): part[r][cg*32+la*4+e] += t
        for r in range(BM):
            if r < rows:
                for c in range(BN): out[r][tile*BN+c] += part[r][c]
    ref = [[sum((x[r][kk]) * ((q[c][kk]-8)*s[c][kk//128]) for kk in range(k)) for c in range(n)] for r in range(rows)]
    return max(abs(out[r][c]-ref[r][c]) for r in range(rows) for c in range(n))
