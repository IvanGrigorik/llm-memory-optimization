"""PyTorch version of the multi-step 3D 7-point Jacobi stencil, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu: boundary cells stay fixed, interior cells become
0.5*u + (sum of the six neighbours)/12, repeated `steps` times. Grids are indexed [z, y, x] (x fastest).
    python3 benchmarks/memory/stencil3d/torch_version.py
"""
import statistics

import torch

DEV = "cuda"

CANONICAL = (512, 512, 512, 8)  # nx, ny, nz, steps
SMALL = (64, 32, 16, 5)


def forward(u, steps):
    """Return the grid after `steps` sweeps; u is not modified."""
    v = u.clone()
    for _ in range(steps):
        c = v[1:-1, 1:-1, 1:-1]
        nb = (v[1:-1, 1:-1, :-2] + v[1:-1, 1:-1, 2:] + v[1:-1, :-2, 1:-1] + v[1:-1, 2:, 1:-1]
              + v[:-2, 1:-1, 1:-1] + v[2:, 1:-1, 1:-1])
        w = v.clone()
        w[1:-1, 1:-1, 1:-1] = 0.5 * c + nb * (1.0 / 12.0)
        v = w
    return v


def make_inputs(shape=CANONICAL, seed=23):
    nx, ny, nz, steps = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = (torch.randint(0, 2049, (nz, ny, nx), device=DEV, generator=g) - 1024).float() / 1024
    return u, steps


compiled = torch.compile(forward, mode="max-autotune-no-cudagraphs")


def bench(fn, args, warmups=10, samples=30):
    for _ in range(warmups):
        fn(*args)
    torch.cuda.synchronize()
    times = []
    for _ in range(samples):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
    return statistics.median(times)


if __name__ == "__main__":
    args = make_inputs(CANONICAL, seed=23)
    eager_out, compiled_out = forward(*args), compiled(*args)
    print("eager vs torch.compile max abs diff:", float((eager_out - compiled_out).abs().max()))
    del eager_out, compiled_out
    print(f"eager {bench(forward, args):.3f} ms, torch.compile {bench(compiled, args):.3f} ms")
