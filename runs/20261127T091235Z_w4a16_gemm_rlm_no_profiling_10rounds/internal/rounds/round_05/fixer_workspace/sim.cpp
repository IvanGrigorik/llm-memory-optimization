
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
using namespace std;

// packed_w as uint4 view: [n][kwords/4] with lane_col 16B windows
struct U4 { unsigned int x,y,z,w; };

template <int BM, int BN, int KC, int CNT>
void kern(const float* x, const U4* pw, float* y, int m, int n, int k, int row0, int col0, int rows,
          int gx, int gy) {
    constexpr int NPAIR = KC / 4;
    constexpr int BP = KC * 2;
    constexpr int ROWPAD = BP + 8;
    static float sx[BM][ROWPAD];
    // only block gx,gy
    const int bIdx_x = gx, bIdx_y = gy;
    const int tid_ = 0; (void)tid_;
    for (int tid = 0; tid < 256; ++tid) for (int r = 0; r < BM; ++r) for (int c = 0; c < ROWPAD; ++c) sx[r][c] = 0.f;
    int tid = 0; (void)tid;
    const int lane = 0, warp = 0; (void)lane; (void)warp;
    const int kwords = k / 8;
    const int L = 32;
  for (int t = 0; t < k / BP; ++t) {
    for (int tt = 0; tt < 256; ++tt) {
      const int rbase = tt >> 3, kq = tt & 7;
      const int xrow0 = row0 + bIdx_y * BM;
      const int xrows = min(BM, rows - bIdx_y * BM);
      for (int p = 0; p < 4; ++p) {
        const int r = rbase + p * 32;
        float v[8];
        for (int j = 0; j < 8; ++j) v[j] = 0.f;
        if (r < xrows) for (int j = 0; j < 8; ++j) v[j] = x[(size_t)(xrow0 + r) * k + t * BP + kq * 8 + j];
        for (int j = 0; j < 8; ++j) sx[r][kq * 8 + j] = v[j];
      }
    }
    // consume with all 8 warps, 32 lanes
    for (int w = 0; w < 8; ++w) {
      const int Wr = w;
      const int wcol = (w) * 8 + 0; (void)wcol;
      for (int l = 0; l < L; ++l) {
        const int rbase = l >> 3;
        const int kq = l & 7;
        const int gcol0 = col0 + bIdx_x * BN + (Wr << 3);
        const int lane_col = gcol0 + (l & 7) + ((l >> 3) << 3);
        const int idx0 = CNT / 2 + (Wr & 1) * (BM / 2) + kq * (BM / (2 * CNT));
        for (int i = 0; i < NPAIR; ++i) {
          const int rr = idx0 + (CNT - 1 - i);
          if (rr < 0 || rr >= BM) { printf("BAD ROW %d (idx0=%d CNT=%d)\n", rr, idx0, CNT); exit(1); }
          U4 wv = pw[(size_t)lane_col * (kwords / 4) + t * NPAIR + i];
          const int cb = l << 3;
          if (cb + 7 >= ROWPAD) { printf("BAD COL\n"); exit(1); }
        }
      }
    }
  }
}

int main() {
  // check row coverage for BM=32, CNT=1 and CNT=32
  for (int CNT : {1, 32}) {
    int cover[32]; for (auto&c:cover) c=0;
    for (int w = 0; w < 8; ++w) for (int l = 0; l < 32; ++l) {
      const int kq = l & 7;
      const int idx0 = CNT / 2 + (w & 1) * (32 / 2) + kq * (32 / (2 * CNT));
      for (int i = 0; i < 32/CNT; ++i) { int rr = idx0 + (CNT - 1 - i); cover[rr]++; }
    }
    printf("CNT=%d:", CNT); for (int i=0;i<32;++i) printf(" %d", cover[i]); printf("\n");
  }
  return 0;
}
