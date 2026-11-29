"""PyTorch version of the SpMV-patterns benchmark (CSR @ x via cuSPARSE), eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's four patterns (same structure, not bit-identical
values). Run directly to check eager against torch.compile and time both on every timed pattern:
    python3 benchmarks/memory/spmv_patterns/torch_version.py
make_inputs(shape, seed) takes shape = (rows, cols, pattern); CANONICAL is the power-law pattern so that
scripts/memory_suite2_compare.py works unchanged, and PATTERNS lists all four timed patterns.
"""
import statistics

import torch

DEV = "cuda"

PATTERNS = {
    "power_law": (16777216, 16777216, "power_law"),
    "banded": (4194304, 4194304, "banded"),
    "uniform": (8388608, 8388608, "uniform"),
    "road": (33554432, 33554432, "road"),
}
CANONICAL = PATTERNS["power_law"]
SMALL = (1000, 777, "uniform")


def forward(a_csr, x):
    """y = A @ x with A a CSR tensor (cuSPARSE in eager; torch.compile calls the same op)."""
    return a_csr @ x


def make_inputs(shape=CANONICAL, seed=23):
    rows, cols, pattern = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    if pattern == "power_law":
        u = torch.rand(rows, device=DEV, generator=g).double().clamp_min(1e-12)
        lengths = torch.clamp(torch.floor(2.5 * u ** -0.75) - 1, max=min(65536, cols)).long()
    elif pattern == "banded":
        lengths = torch.full((rows,), min(32, cols), device=DEV, dtype=torch.long)
    elif pattern == "road":
        lengths = torch.clamp(2 + torch.randint(0, 4, (rows,), device=DEV, generator=g), max=cols)
    else:  # uniform, 0..32 per row (0..20 for the small check shape)
        lengths = torch.randint(0, 33 if rows > 1000 else 21, (rows,), device=DEV, generator=g)
    row_ptr = torch.zeros(rows + 1, device=DEV, dtype=torch.long)
    row_ptr[1:] = torch.cumsum(lengths, 0)
    nnz = int(row_ptr[-1])
    row_of = torch.repeat_interleave(torch.arange(rows, device=DEV), lengths)
    if pattern == "banded":
        col = row_of - 64 + torch.randint(0, 129, (nnz,), device=DEV, generator=g)
    elif pattern == "road":
        col = row_of - 4096 + torch.randint(0, 8193, (nnz,), device=DEV, generator=g)
    else:
        col = torch.randint(0, cols, (nnz,), device=DEV, generator=g)
    col = col.clamp(0, cols - 1)
    col = col[torch.argsort(row_of * cols + col)]  # sorted within each row
    val = (torch.randint(0, 16, (nnz,), device=DEV, generator=g) - 8).float() / 8
    x = (torch.randint(0, 33, (cols,), device=DEV, generator=g) - 16).float() / 16
    return torch.sparse_csr_tensor(row_ptr.int(), col.int(), val, (rows, cols)), x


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
    for name, shape in PATTERNS.items():
        args = make_inputs(shape, seed=23)
        eager_out, compiled_out = forward(*args), compiled(*args)
        same = torch.equal(eager_out, compiled_out)
        del eager_out, compiled_out
        print(f"{name}: eager matches torch.compile: {same}; "
              f"eager {bench(forward, args):.3f} ms, torch.compile {bench(compiled, args):.3f} ms")
        del args
        torch.cuda.empty_cache()
