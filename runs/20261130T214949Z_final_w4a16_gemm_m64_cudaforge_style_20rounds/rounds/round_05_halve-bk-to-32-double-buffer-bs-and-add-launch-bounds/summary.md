{
  "bottleneck": "Occupancy limited to 3 blocks/SM by 70 registers and 31.7 KB shared memory; 42% warp occupancy and 15% barrier stalls.",
  "optimisation method": "Halve BK to 32, double-buffer Bs, and add __launch_bounds__(256,4) to reach 4 blocks/SM and overlap dequantization with MMA.",
  "modification plan": "Set BK=32; declare Bs[2][BN][BK+8] and Wraw[2][BN*4]; unpack next Bs while computing current MMA; cap registers at 64 with __launch_bounds__(256,4)."
}
