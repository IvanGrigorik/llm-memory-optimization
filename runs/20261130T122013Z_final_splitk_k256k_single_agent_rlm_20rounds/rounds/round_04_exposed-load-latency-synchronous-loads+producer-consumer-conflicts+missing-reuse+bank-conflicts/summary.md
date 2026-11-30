Same 256x128 design as previous, with separate shared-memory stage strides for A (32 KB) and B (16 KB); the single 16 KB stride was wrong now that the A tile is twice the B tile.
