
import random
rows, n, k, splitK, BN, BM, NWARP, KC, BKC = 3,256,128,1,128,8,8,32,128
random.seed(3)
nvec = k>>5; nchunk = k//BKC
for tile in range((n+BN-1)//BN):
  for gy in range(splitK):
    for warp in range(NWARP):
      for lane in range(32):
        ql = lane&3
        for cnode in range(nchunk):
          node0 = (gy*nchunk + cnode)*NWARP + warp
          for v in range(4):
            nd = node0 + v*NWARP
            flat = 4*ql*nvec + nd
            if flat//nvec >= BN or (nd*KC)>>7 >= k//128:
                print("BAD", tile,gy,warp,lane,cnode,v,nd,flat,flat//nvec,(nd*KC)>>7)
                raise SystemExit
print("clean")
