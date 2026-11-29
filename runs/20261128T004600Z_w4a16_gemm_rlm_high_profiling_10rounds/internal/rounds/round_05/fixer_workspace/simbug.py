
def simulate_bug(m, n, k, CGL, RP, WR, KS, NBP, FUSEX):
    """Byte-address-faithful model: x is addressed exactly as in the kernel."""
    G = k//128; W = k//8; CB = 32; ROWL = 32//CGL
    ROWS = ROWL*RP*WR; THREADS = 32*WR*KS; NA = RP*4
    SP = CB+4; ST = 32*WR+1
    GC = (G+KS-1)//KS
    x, qw, sc, wv, nib = make_inputs(m, n, k, seed=99)
    pw, ps = prepare(qw, sc, n, k)
    nrb = (m+ROWS-1)//ROWS
    xstride = nrb*ROWS
    KBP = G*128 + 8
    x16 = [[int(round(x[r][kk]*16)) for kk in range(k)] for r in range(m)]
    def pack8(b):
        lo = (b[0]&0xFF) | ((b[2]&0xFF)<<8) | ((b[4]&0xFF)<<16) | ((b[6]&0xFF)<<24)
        hi = (b[1]&0xFF) | ((b[3]&0xFF)<<8) | ((b[5]&0xFF)<<16) | ((b[7]&0xFF)<<24)
        return (lo,hi)
    xqb = [0]*(W*xstride*8)          # flat byte buffer, [word][row] uint2
    xg = [0]*(xstride*G)
    for word in range(W):
        for row in range(xstride):
            if row < m:
                lo, hi = pack8(x16[row][word*8:word*8+8])
                o = (word*xstride + row)*8
                for q in range(4):
                    xqb[o+q]   = (lo >> (8*q)) & 0xFF
                    xqb[o+4+q] = (hi >> (8*q)) & 0xFF
    for row in range(xstride):
        for g in range(G):
            xg[row*G+g] = sum(x16[row][g*128:(g+1)*128]) if row < m else 0
    tiles = {}
    if FUSEX:
        for by in range(nrb):
            buf = [0]*(ROWS*KBP)
            for r in range(ROWS):
                row = by*ROWS + r
                for w in range(G*16):
                    if row < m:
                        lo, hi = pack8(x16[row][w*8:w*8+8])
                    else:
                        lo = hi = 0
                    o = r*KBP + w*8
                    for q in range(4):
                        buf[o+q] = (lo>>(8*q))&0xFF
                        buf[o+4+q] = (hi>>(8*q))&0xFF
            tiles[by] = buf
    def rd_bytes(buf, off):
        lo = buf[off] | (buf[off+1]<<8) | (buf[off+2]<<16) | (buf[off+3]<<24)
        hi = buf[off+4] | (buf[off+5]<<8) | (buf[off+6]<<16) | (buf[off+7]<<24)
        return (lo, hi)
    out = [[0.0]*n for _ in range(m)]
    gstep = 128 if FUSEX else 16*xstride*8
    wstep = 8   # OLD buggy: word step
    for cb in range(n//CB):
        for by in range(nrb):
            res = {}
            for warp in range(WR*KS):
                wr_ = warp % WR; slice_ = warp // WR
                g0 = slice_*GC; g1 = min(g0+GC, G)
                for lane in range(32):
                    cgl = lane % CGL; rl = lane // CGL
                    c0 = cb*CB + cgl*4; c0b = cgl*4
                    rowl = wr_*(ROWL*RP) + rl
                    if FUSEX:
                        xrow = [(rowl + r*ROWL)*KBP + g0*128 for r in range(RP)]
                        buf = tiles[by]
                    else:
                        xrow = [rowl*8 + g0*gstep + (r*ROWL)*xstride*8 for r in range(RP)]  # OLD buggy row stride
                        buf = xqb
                    acc = [0.0]*NA
                    pwg = (cb*W + g0*16)*CB + cgl*4
                    NB = NBP; PD = NB-1
                    wb = [None]*NB; wtag = [None]*NB
                    xb = [None]*2; xtag = [None]*2
                    def ldw(base, j):
                        idx = base + j*CB
                        return (pw[idx], pw[idx+1], pw[idx+2], pw[idx+3])
                    def ldx(off):
                        return [rd_bytes(buf, xrow[r] + off) for r in range(RP)]
                    if g0 < g1:
                        for i in range(PD):
                            wb[i] = ldw(pwg, i); wtag[i] = (g0, i)
                        xb[0] = ldx(0); xtag[0] = (g0, 0)
                    for g in range(g0, g1):
                        scl = [ps[g*n + cb*CB + c0b + t] for t in range(4)]
                        cn = [-8*(xg[(by*ROWS + rowl + r*ROWL)*G + g]) for r in range(RP)]
                        S = [cn[r] for r in range(RP) for t in range(4)]
                        pwn = pwg + 16*CB if (g+1 < g1) else pwg
                        for j in range(16):
                            jp = j + PD
                            pl = (g, jp) if jp < 16 else ((g+1, jp-16) if (g+1 < g1) else (g, jp-16))
                            if jp < 16:
                                wb[(j+PD)&(NB-1)] = ldw(pwg, jp)
                            else:
                                wb[(j+PD)&(NB-1)] = ldw(pwn, jp-16)
                            wtag[(j+PD)&(NB-1)] = pl
                            xoff = (j+1)*wstep if j < 15 else (gstep if (g+1 < g1) else 0)
                            xb[(j+1)&1] = ldx(xoff)
                            xtag[(j+1)&1] = (g, j+1) if j < 15 else ((g+1,0) if (g+1<g1) else (g,0))
                            assert wtag[j&(NB-1)] == (g,j), ("w", wtag[j&(NB-1)], (g,j), NB)
                            assert xtag[j&1] == (g,j), ("x", xtag[j&1], (g,j))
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
                        pwg += 16*CB
                        for r in range(RP): xrow[r] += gstep
                    res[(slice_, wr_, lane)] = acc
            for warp in range(WR):
                for lane in range(32):
                    cgl = lane % CGL; rl = lane // CGL
                    acc = res[(0, warp, lane)][:]
                    for s in range(1, KS):
                        acc = [a+b for a,b in zip(acc, res[(s, warp, lane)])]
                    c0 = cb*CB + cgl*4
                    rowl = warp*(ROWL*RP)+rl
                    for r in range(RP):
                        row = by*ROWS + rowl + r*ROWL
                        if row < m:
                            for t in range(4):
                                out[row][c0+t] = f2h(acc[r*4+t])
    return out, x, wv, sc

def check_bug(m,n,k,CGL,RP,WR,KS,NB,FUSEX):
    out, x, wv, sc = simulate_bug(m,n,k,CGL,RP,WR,KS,NB,FUSEX)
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
