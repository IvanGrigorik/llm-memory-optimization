"""PyTorch version of the scatter-add benchmark, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (same structure, not
bit-identical values). Run directly to check eager against torch.compile and time both on the canonical shape:
    python3 benchmarks/memory/scatter_add/torch_version.py
scripts/memory_suite2_compare.py imports forward() and make_inputs() from here.
"""
import statistics

import torch

DEV = "cuda"

DIM = 128
CANONICAL = (4194304, 1048576)  # n, num_rows
SMALL = (100003, 5000)


def forward(grad, index, num_rows):
    """table[r] = sum of grad[i] over index[i] == r; the clear is part of the call, as in the kernel."""
    return torch.zeros(num_rows, grad.shape[1], device=grad.device, dtype=grad.dtype).index_add_(0, index, grad)


def make_inputs(shape=CANONICAL, seed=23):
    n, rows = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    cdf = torch.cumsum(torch.arange(1, rows + 1, device=DEV, dtype=torch.float64) ** -1.1, 0)  # Zipf(1.1)
    rank = torch.searchsorted(cdf, torch.rand(n, device=DEV, generator=g).double() * cdf[-1]).clamp(max=rows - 1)
    index = (rank * 1000003 + seed) % rows  # hot rows spread over the table
    grad = (torch.randint(0, 33, (n, DIM), device=DEV, generator=g) - 16).float() / 16
    return grad, index, rows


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
