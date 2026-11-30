"""PyTorch version of the W4A16 GEMM benchmark, eager and with torch.compile.

Same operation as kernel.cuh / driver.cu: y = x @ W.T with W[c][kk] = (nibble - 8) * scale[c][kk // 128], FP16 x,
FP32 accumulation, FP16 y. Inputs follow the driver's distributions (same structure, not bit-identical values).

Two variants are timed, each eager and compiled:
- `forward`: takes the packed 4-bit weights, like the CUDA kernels. The unpacking is part of the timed call.
- `forward_fp16`: takes weights already expanded to FP16 (4x the memory, expanded outside the timed call). The
  benchmark does not allow this for the CUDA kernels; it is the plain FP16 GEMM that 4-bit kernels are compared with.

Timing follows the driver: the L2 cache is cleared before every launch, 2 warm-ups, 20 timed launches.
    python3 benchmarks/memory/w4a16_gemm/torch_version.py
"""
import statistics

import torch

DEV = "cuda"
GROUP = 128
SHAPES = [(1, 11008, 4096), (16, 11008, 4096), (64, 11008, 4096)]  # m, n, k: the timed shapes


def unpack(qweight, scales):
    """The n x k FP16 weight matrix from packed nibbles (low nibble first) and one FP16 scale per 128 weights."""
    n, k8 = qweight.shape
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    q = ((qweight.unsqueeze(-1) >> shifts) & 15).reshape(n, k8 * 8)
    return (q - 8).half() * scales.repeat_interleave(GROUP, dim=1)


def forward(x, qweight, scales):
    return torch.mm(x, unpack(qweight, scales).t(), out_dtype=torch.float32).half()


def forward_fp16(x, weight):
    return torch.mm(x, weight.t(), out_dtype=torch.float32).half()


def make_inputs(shape, seed=23):
    """x uniform in [-1, 1) times a power of two per row, one large value at a position whose weight is zero in
    every column; random nibbles; scales uniform in [1/128, 1/64). As in driver.cu."""
    m, n, k = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    row_scale = 2.0 ** (torch.randint(0, 8, (m, 1), device=DEV, generator=g).float() - 4)
    x = (2 * torch.rand(m, k, device=DEV, generator=g) - 1) * row_scale
    hot = int(torch.randint(0, k, (1,), device=DEV, generator=g))
    sign = torch.randint(0, 2, (m,), device=DEV, generator=g).float() * 2 - 1
    x[:, hot] = 4096.0 * sign * row_scale[:, 0]
    qweight = torch.randint(-2**31, 2**31, (n, k // 8), device=DEV, generator=g).int()
    shift = 4 * (hot % 8)
    qweight[:, hot // 8] = (qweight[:, hot // 8] & ~(15 << shift)) | (8 << shift)
    scales = ((1 + torch.rand(n, k // GROUP, device=DEV, generator=g)) / 128).half()
    return x.half(), qweight, scales


def check(x, qweight, scales, y, columns=512):
    """The driver's rule on a sample of columns: the exact sum rounded to FP16, or error <= sum|x*w| / 1024."""
    w = unpack(qweight[:columns], scales[:columns]).double()
    exact = x.double() @ w.t()
    bound = (x.double().abs() @ w.abs().t()) / 1024
    got = y[:, :columns].double()
    ok = (got == exact.half().double()) | ((got - exact).abs() <= bound)
    return bool(ok.all()), float((got - exact).abs().max())


def bench(fn, args, flush, warmups=2, samples=20):
    """CUDA-event times of fn(*args) in ms, each launch with a cold L2."""
    times = []
    for index in range(warmups + samples):
        flush.zero_()
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        stop.record()
        stop.synchronize()
        if index >= warmups:
            times.append(start.elapsed_time(stop))
    return times


if __name__ == "__main__":
    print("torch", torch.__version__, "|", torch.cuda.get_device_name(0))
    flush = torch.empty(2 * 96 * 1024 * 1024, dtype=torch.uint8, device=DEV)  # twice the 96 MiB L2
    compiled = torch.compile(forward, mode="max-autotune-no-cudagraphs")
    compiled_fp16 = torch.compile(forward_fp16, mode="max-autotune-no-cudagraphs")
    variants = [("packed 4-bit in, eager", forward, False), ("packed 4-bit in, torch.compile", compiled, False),
                ("FP16 weights in, eager", forward_fp16, True), ("FP16 weights in, torch.compile", compiled_fp16, True)]
    for shape in SHAPES:
        x, qweight, scales = make_inputs(shape)
        weight = unpack(qweight, scales).contiguous()
        results = {}
        for name, fn, expanded in variants:
            args = (x, weight) if expanded else (x, qweight, scales)
            for _ in range(3):
                fn(*args)  # compile and warm up outside the measurement
            correct, error = check(x, qweight, scales, fn(*args))
            runs = [bench(fn, args, flush) for _ in range(5)]
            results[name] = (runs, correct, error)
        print(f"\nshape m={shape[0]} n={shape[1]} k={shape[2]}")
        for name, (runs, correct, error) in results.items():
            medians = [statistics.median(run) for run in runs]
            every = [value for run in runs for value in run]
            print(f"  {name:32s} median of 5 runs {statistics.median(medians):8.4f} ms  (run medians "
                  f"{min(medians):.4f}-{max(medians):.4f}; all launches {min(every):.4f}-{max(every):.4f})  "
                  f"correct={correct} max_abs_error={error:.4f}")
