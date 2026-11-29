"""PyTorch version of the EmbeddingBag (sum) benchmark, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (Zipf-like indices scattered over a
power-of-two table; same structure, not bit-identical values).
    python3 benchmarks/memory/embedding_bag/torch_version.py
"""
import statistics

import torch
import torch.nn.functional as F

DEV = "cuda"

CANONICAL = (4194304, 128, 131072, 63)  # num_rows, dim, num_bags, longest bag
SMALL = (65536, 64, 10000, 63)


def forward(table, indices, offsets):
    """out[b] = sum of table rows indices[offsets[b]:offsets[b+1]] (offsets has num_bags + 1 entries)."""
    return F.embedding_bag(indices, table, offsets, mode="sum", include_last_offset=True)


def make_inputs(shape=CANONICAL, seed=23):
    num_rows, dim, num_bags, max_bag = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    lengths = torch.randint(0, max_bag + 1, (num_bags,), device=DEV, generator=g)
    offsets = torch.zeros(num_bags + 1, device=DEV, dtype=torch.long)
    offsets[1:] = torch.cumsum(lengths, 0)
    u = torch.rand(int(offsets[-1]), device=DEV, generator=g).double()
    idx = torch.clamp(torch.floor(num_rows * u ** 3), max=num_rows - 1).long()
    idx = (idx * 0x9E3779B1) & (num_rows - 1)  # scatter hot rows (num_rows is a power of two)
    table = (torch.randint(0, 32, (num_rows, dim), device=DEV, generator=g) - 16).float() / 16
    return table, idx, offsets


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
