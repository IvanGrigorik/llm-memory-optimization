"""PyTorch version of the SpMM benchmark (CSR @ dense via cuSPARSE), eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (same structure, not bit-identical
values). Run directly to check eager against torch.compile and time both on the canonical shape:
    python3 benchmarks/memory/spmm/torch_version.py
"""
import statistics

import torch

DEV = "cuda"

CANONICAL = (2097152, 2097152, 64, 4096)  # rows, cols, n, longest row
SMALL = (1000, 777, 64, 4096)


def forward(a_csr, b):
    """C = A @ B with A a CSR tensor and B dense row-major (cuSPARSE SpMM)."""
    return a_csr @ b


def make_inputs(shape=CANONICAL, seed=23):
    rows, cols, n, max_row = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = torch.rand(rows, device=DEV, generator=g).double().clamp_min(1e-12)
    lengths = torch.clamp(torch.floor(2.5 * u ** -0.75) - 1, max=min(max_row, cols)).long()  # Pareto, mean ~8
    row_ptr = torch.zeros(rows + 1, device=DEV, dtype=torch.long)
    row_ptr[1:] = torch.cumsum(lengths, 0)
    nnz = int(row_ptr[-1])
    row_of = torch.repeat_interleave(torch.arange(rows, device=DEV), lengths)
    col = torch.randint(0, cols, (nnz,), device=DEV, generator=g)
    col = col[torch.argsort(row_of * cols + col)]
    val = (torch.randint(0, 16, (nnz,), device=DEV, generator=g) - 8).float() / 8
    b = (torch.randint(0, 33, (cols, n), device=DEV, generator=g) - 16).float() / 16
    return torch.sparse_csr_tensor(row_ptr.int(), col.int(), val, (rows, cols)), b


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
    print("eager matches torch.compile:", torch.equal(eager_out, compiled_out))
    del eager_out, compiled_out
    print(f"eager {bench(forward, args):.3f} ms, torch.compile {bench(compiled, args):.3f} ms")
