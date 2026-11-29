
def simulate(m, n, k, CGL, RP, WR, KS, NBP, FUSEX):
    G = k//128; W = k//8; CB = 32; ROWL = 32//CGL
    ROWS = ROWL*RP*WR; THREADS = 32*WR*KS; NA = RP*4
    SP = CB+4; ST = 32*WR+1
    GC = (G+KS-1)//KS
    x, qw, sc, wv, nib = make_inputs(m, n, k, seed=1234)
    pw, ps = prepare(qw, sc, n, k)
    nrb = (m+ROWS-1)//ROWS
    xstride = nrb*ROWS
    x16 = [[int(round(x[r][kk]*16)) for kk in range(k)] for r in range(m)]
    assert all(-128 <= v <= 127 for row in x16 for v in row)
    def pack8(b):
        lo = (b[0]&0xFF) | ((b[2]&0xFF)<<8) | ((b[4]&0xFF)<<16) | ((b[6]&0xFF)<<24)
        hi = (b[1]&0xFF) | ((b[3]&0xFF)<<8) | ((b[5]&0xFF)<<16) | ((b[7]&0xFF)<<24)
        return (lo,hi)
    xq = {}; xg = {}
    if FUSEX == 0:
        for word in range(W):
            for row in range(xstride):
                xq[(word,row)] = pack8(x16[row][word*8:word*8+8]) if row < m else (0,0)
        for row in range(xstride):
            for g in range(G):
                xg[(row,g)] = sum(x16[row][g*128:(g+1)*128]) if row < m else 0
    sxt = {}; sxgF = {}
    if FUSEX == 1:
        for by in range(nrb):
            for s in range(KS):
                g0 = s*GC; g1 = min(g0+GC, G); ng = max(0, g1-g0)
                wpr = ng*16
                for r in range(ROWS):
                    row = by*ROWS + r
                    for w in range(wpr):
                        sxt[(by,s,r,w)] = pack8(x16[row][g0*128 + w*8: g0*128 + w*8 + 8]) if row < m else (0,0)
                    for gl in range(ng):
                        sxgF[(by,s,r,gl)] = sum(x16[row][(g0+gl)*128:(g0+gl+1)*128]) if row < m else 0
    out = [[0.0]*n for _ in range(m)]
    for cb in range(n//CB):
        for by in range(nrb):
            res = {}
            for warp in range(WR*KS):
                wr_ = warp % WR; slice_ = warp // WR
                g0 = slice_*GC; g1 = min(g0+GC, G); ng = max(0,g1-g0)
                for lane in range(32):
                    cgl = lane % CGL; rl = lane // CGL
                    c0 = cb*CB + cgl*4
                    c0b = cgl*4
                    rowl = wr_*(ROWL*RP) + rl
                    row0 = by*ROWS + rowl
                    acc = [0.0]*NA
                    def ldx(g, j, r):
                        if FUSEX: return sxt[(by,slice_, rowl + r*ROWL, (g-g0)*16 + j)]
                        return xq[(g*16+j, row0 + r*ROWL)]
                    def ldw(g, j):
                        base = (cb*W + g*16 + j)*CB + cgl*4
                        return (pw[base], pw[base+1], pw[base+2], pw[base+3])
                    def lds(g):
                        return [ps[g*n + cb*CB + c0b + t] for t in range(4)]
                    def ldxg(g, r):
                        if FUSEX: return sxgF[(by,slice_, rowl + r*ROWL, g-g0)]
                        return xg[(row0 + r*ROWL, g)]
                    NB = NBP; PD = NB-1
                    wb = [None]*NB; wtag=[None]*NB
                    xb = [None]*2; xtag=[None]*2
                    if g0 < g1:
                        for i in range(PD):
                            wb[i] = ldw(g0, i); wtag[i]=(g0,i)
                        xb[0] = [ldx(g0,0,r) for r in range(RP)]; xtag[0]=(g0,0)
                    for g in range(g0, g1):
                        scl = lds(g)
                        cn = [-8*ldxg(g,r) for r in range(RP)]
                        S = [cn[r] for r in range(RP) for t in range(4)]
                        for j in range(16):
                            jp = j+PD
                            pl = (g, jp) if jp < 16 else ((g+1, jp-16) if (g+1 < g1) else (g, jp-16))
                            wb[(j+PD)&(NB-1)] = ldw(*pl); wtag[(j+PD)&(NB-1)] = pl
                            xn = (g, j+1) if j < 15 else ((g+1,0) if (g+1<g1) else (g,0))
                            xb[(j+1)&1] = [ldx(xn[0], xn[1], r) for r in range(RP)]
                            xtag[(j+1)&1] = xn
                            assert wtag[j&(NB-1)] == (g,j), ("w",wtag[j&(NB-1)], g, j, NB, RP, WR, KS)
                            assert xtag[j&1] == (g,j), ("x",xtag[j&1], g, j)
                            u = wb[j&(NB-1)]; xs = xb[j&1]
                            for t in range(4):
                                a = u[t] & 0x0F0F0F0F
                                b = (u[t] >> 4) & 0x0F0F0F0F
                                for r in range(RP):
                                    lo, hi = xs[r]
                                    for q in range(4):
                                        ba = (a>>(8*q))&0xFF; bb = (b>>(8*q))&0xFF
                                        xa = (lo>>(8*q))&0xFF; xbb = (hi>>(8*q))&0xFF
                                        if xa >= 128: xa -= 256
                                        if xbb >= 128: xbb -= 256
                                        S[r*4+t] += ba*xa + bb*xbb
                        for r in range(RP):
                            for t in range(4):
                                acc[r*4+t] += scl[t]*0.0625*S[r*4+t]
                    res[(slice_, wr_, lane)] = acc
            for warp in range(WR):
                for lane in range(32):
                    cgl = lane % CGL; rl = lane // CGL
                    acc = res[(0, warp, lane)][:]
                    for s in range(1, KS):
                        acc = [a+b for a,b in zip(acc, res[(s, warp, lane)])]
                    c0 = cb*CB + cgl*4
                    rowl = warp*(ROWL*RP)+rl
                    row0 = by*ROWS + rowl
                    for r in range(RP):
                        row = row0 + r*ROWL
                        if row < m:
                            for t in range(4):
                                out[row][c0+t] = f2h(acc[r*4+t])
    return out, x, wv, sc

def check(m,n,k,CGL,RP,WR,KS,NB,FUSEX):
    out, x, wv, sc = simulate(m,n,k,CGL,RP,WR,KS,NB,FUSEX)
    ref = reference(x, wv, sc, m, n, k)
    worst = 0.0; fails = 0
    for r in range(m):
        for c in range(n):
            err = abs(out[r][c]-ref[r][c])
            tol = sum(abs(x[r][kk]*wv[c][kk]) for kk in range(k))/1024.0
            worst = max(worst, err/max(tol,1e-30))
            if err > tol and out[r][c] != f2h(ref[r][c]):
                fails += 1
    return fails, worst
