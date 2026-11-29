"""PyTorch version of the CSR SpMV benchmark, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (same structure, not
bit-identical values). Run directly to check eager against torch.compile and time both on the canonical shape:
    python3 benchmarks/memory/spmv/torch_version.py
scripts/memory_suite2_compare.py imports forward() and make_inputs() from here.
"""
import statistics

import torch

DEV = "cuda"

CANONICAL = (16777216, 16777216, 65536)  # rows, cols, longest row
SMALL = (1000, 777, 65536)


def forward(a_csr, x):
    """y = A @ x with A a CSR tensor (cuSPARSE in eager; torch.compile calls the same op)."""
    return a_csr @ x


def make_inputs(shape=CANONICAL, seed=23):
    rows, cols, max_row = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    u = torch.rand(rows, device=DEV, generator=g).double().clamp_min(1e-12)
    lengths = torch.clamp(torch.floor(2.5 * u ** -0.75) - 1, max=min(max_row, cols)).long()  # Pareto, mean ~8
    row_ptr = torch.zeros(rows + 1, device=DEV, dtype=torch.long)
    row_ptr[1:] = torch.cumsum(lengths, 0)
    nnz = int(row_ptr[-1])
    row_of = torch.repeat_interleave(torch.arange(rows, device=DEV), lengths)
    col = torch.randint(0, cols, (nnz,), device=DEV, generator=g)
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
    args = make_inputs(CANONICAL, seed=23)
    eager_out, compiled_out = forward(*args), compiled(*args)
    print("eager matches torch.compile:", torch.equal(eager_out, compiled_out))
    del eager_out, compiled_out
    print(f"eager {bench(forward, args):.3f} ms, torch.compile {bench(compiled, args):.3f} ms")
