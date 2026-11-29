"""PyTorch version of the inclusive scan benchmark, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (same structure, not
bit-identical values). Run directly to check eager against torch.compile and time both on the canonical shape:
    python3 benchmarks/memory/scan/torch_version.py
scripts/memory_suite2_compare.py imports forward() and make_inputs() from here.
"""
import statistics

import torch

DEV = "cuda"

CANONICAL = 268435456  # n
SMALL = 100003


def forward(x):
    """Inclusive prefix sum wrapping modulo 2^32 (uint32 bits carried in int32; CUB in eager)."""
    return torch.cumsum(x, dim=0, dtype=torch.int32)


def make_inputs(n=CANONICAL, seed=23):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randint(-2**31, 2**31, (n,), device=DEV, generator=g).int(),)


compiled = torch.compile(forward, mode="max-autotune-no-cudagraphs")


def bench(fn, args, warmups=10, samples=30):
    """Median CUDA-event time of fn(*args) in ms."""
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
    print("eager matches torch.compile:", torch.equal(eager_out, compiled_out))
    del eager_out, compiled_out
    print(f"eager {bench(forward, args):.3f} ms, torch.compile {bench(compiled, args):.3f} ms")
