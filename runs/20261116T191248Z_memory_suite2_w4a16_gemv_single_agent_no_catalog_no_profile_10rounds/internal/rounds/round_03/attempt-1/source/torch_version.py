"""PyTorch version of the W4A16 GEMV benchmark, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (same structure, not
bit-identical values). Run directly to check eager against torch.compile and time both on the canonical shape:
    python3 benchmarks/memory/w4a16_gemv/torch_version.py
scripts/memory_suite2_compare.py imports forward() and make_inputs() from here.
"""
import statistics

import torch

DEV = "cuda"

GROUP = 128
CANONICAL = (4, 57344, 16384)  # m, n, k
SMALL = (3, 1000, 384)


def forward(x, qweight, scales):
    """Unpack the int4 weights to FP16 (low nibble first, minus 8, times the group scale), then one GEMM with
    FP32 accumulation and output."""
    n, k8 = qweight.shape
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    q = ((qweight.unsqueeze(-1) >> shifts) & 15).reshape(n, k8 * 8)
    w = (q - 8).half() * scales.repeat_interleave(GROUP, dim=1)
    return torch.mm(x, w.t(), out_dtype=torch.float32)


def make_inputs(shape=CANONICAL, seed=23):
    m, n, k = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = ((torch.randint(0, 33, (m, k), device=DEV, generator=g) - 16).float() / 16).half()
    qweight = torch.randint(-2**31, 2**31, (n, k // 8), device=DEV, generator=g).int()
    scales = (2.0 ** -torch.randint(0, 4, (n, k // GROUP), device=DEV, generator=g).float()).half()
    return x, qweight, scales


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
