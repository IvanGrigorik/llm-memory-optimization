
import random
def emulate(rows, n, k, splitK, BN=128, BM=8, NWARP=8, KC=32, BKC=128):
    random.seed(2)
    q = [[random.randint(0,15) for _ in range(k)] for _ in range(n)]
    s = [[random.choice([1,0.5,0.25,0.125]) for _ in range(k//128)] for _ in range(n)]
    x = [[random.randint(-16,16)/16 for _ in range(k)] for _ in range(rows)]
    out = [[0.0]*n for _ in range(rows)]
    nchunk = k//BKC; nvec = nchunk*NWARP
    for tile in range((n+BN-1)//BN):
      for gy in range(splitK):
        accs = {}
        for warp in range(NWARP):
          for lane in range(32):
            cg = lane>>3; la = lane&7; ql=lane&3
            colw = cg*32+la*4
            acc = [[0.0]*4 for _ in range(BM)]
            for cnode in range(nchunk):
                node0 = (gy*nchunk + cnode)*NWARP + warp
                kend = (gy*nchunk+nchunk)*NWARP*KC
                sw = {}
                for v in range(4):
                    node = node0+v*NWARP
                    if node < nvec:
                        sc = s[colw][node*KC//128]
                        qq = q[colw][node*KC:(node+1)*KC]
                    else:
                        sc = 0.0; qq = [8]*KC
                    for j in range(4): sw[(4*v+ql)&15] = [(qq[4*j+c]-8)*sc for c in range(4)]
                ro = ((warp*32+lane)*4)>>7
                for kk in range(node0*KC - ql*4, kend, 4):
                    kb = kk % 128
                    xv = x[ro][kb:kb+4] if ro < rows else [0.0]*4
                    idx = (kk>>2)&15
                    wv = sw[idx] if (4*(idx>>2) + ((4*(idx>>2)+ql)&15) % 4) == (idx & 15) else None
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
for args in [(3,256,128,1),(8,256,256,1),(8,256,256,2),(5,256,384,2),(4,512,128,1),(8,512,1024,1),(8,512,1152,1),(8,512,1152,2)]:
    print(args, emulate(*args))
