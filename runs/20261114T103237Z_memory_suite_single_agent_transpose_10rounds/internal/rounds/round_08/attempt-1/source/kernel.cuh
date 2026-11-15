// Tiled float32 transpose, same staging as the best round (64x64 tile, float4
// loads, 4x4 register transpose, XOR-swizzled 128-bit shared chunks).
// Change: grid axes swapped so blockIdx.x walks input ROWS. Concurrent blocks
// then share one column tile, i.e. they all append to the same 64 output rows,
// giving a small number of long sequential DRAM write streams instead of
// ~45k scattered 256 B write chunks (reads become the scattered side).
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
