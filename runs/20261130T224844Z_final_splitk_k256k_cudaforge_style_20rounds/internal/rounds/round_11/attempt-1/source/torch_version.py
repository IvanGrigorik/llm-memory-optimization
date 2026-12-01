"""PyTorch version of the shape-specific GEMM (splitk_k256k) benchmark, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (same structure, not
bit-identical values). Run directly to check eager against torch.compile and time both on the canonical shape:
    python3 benchmarks/memory/gemm_shapes/splitk_k256k/torch_version.py
scripts/memory_suite2_compare.py imports forward() and make_inputs() from here.
"""
import statistics

import torch

DEV = "cuda"

CANONICAL = (1024, 1024, 262144)  # M, N, K
SMALL = (256, 256, 256)


def forward(a, b):
    """C = A @ B, FP16 inputs, FP32 accumulation and output (cuBLAS in eager)."""
    return torch.mm(a, b, out_dtype=torch.float32)


def make_inputs(shape=CANONICAL, seed=23):
    m, n, k = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    a = (torch.rand(m, k, device=DEV, generator=g) * 2 - 1).half()
    b = (torch.rand(k, n, device=DEV, generator=g) * 2 - 1).half()
    return a, b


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
    print("eager matches torch.compile:", bool(((eager_out - compiled_out).abs() <= 1e-3 + 1e-3 * eager_out.abs()).all()))
    del eager_out, compiled_out
    print(f"eager {bench(forward, args):.3f} ms, torch.compile {bench(compiled, args):.3f} ms")
