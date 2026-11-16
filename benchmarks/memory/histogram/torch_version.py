"""PyTorch version of the histogram benchmark, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (same structure, not
bit-identical values). Run directly to check eager against torch.compile and time both on the canonical shape:
    python3 benchmarks/memory/histogram/torch_version.py
scripts/memory_suite2_compare.py imports forward() and make_inputs() from here.
"""
import statistics

import torch

DEV = "cuda"

CANONICAL = (67108864, 256)  # n, bins
SMALL = (1000, 7)


def forward(data, num_bins):
    """hist[b] = count of data == b, as uint32 counts carried in int32."""
    return torch.bincount(data, minlength=num_bins).int()


def make_inputs(shape=CANONICAL, seed=23):
    n, bins = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    z = torch.randn(n, device=DEV, generator=g)  # normal around the middle bin, std bins/16, clamped
    return torch.floor(bins * 0.5 + z * bins / 16).clamp(0, bins - 1).int(), bins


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
