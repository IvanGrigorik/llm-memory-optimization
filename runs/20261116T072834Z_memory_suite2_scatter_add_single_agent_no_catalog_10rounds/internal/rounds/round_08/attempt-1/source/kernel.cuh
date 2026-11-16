// Scatter-add via counting sort. Round 8: the cold-row reduce keeps full occupancy (6 blocks/SM) but with a
// 2-deep gather pipeline instead of 4, so it no longer spills to local memory (was 134 MB each way).
#pragma once
