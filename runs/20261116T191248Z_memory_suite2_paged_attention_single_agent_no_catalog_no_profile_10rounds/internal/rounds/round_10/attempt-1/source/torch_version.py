"""PyTorch version of the paged-KV decode attention benchmark, eager and with torch.compile.

Same semantics as kernel.cuh / driver.cu. Inputs follow the driver's distributions (same structure, not
bit-identical values). Run directly to check eager against torch.compile and time both on the canonical shape:
    python3 benchmarks/memory/paged_attention/torch_version.py
scripts/memory_suite2_compare.py imports forward() and make_inputs() from here.
"""
import statistics

import torch

DEV = "cuda"

PAGE, DIM = 16, 128
CANONICAL = (64, 32, 8, 1024, 16384)  # batch, q heads, kv heads, max pages per sequence, max length
SMALL = (3, 8, 2, 4, 50)


def forward(q, k_cache, v_cache, block_table, seq_lens, scale):
    """Gather each sequence's K/V through the block table, padded to max_pages * 16 tokens, masked softmax.
    Scores and P*V are FP32: FP16 P misses the benchmark tolerance on short sequences."""
    b, hq, d = q.shape
    hkv = k_cache.shape[2]
    t = torch.arange(block_table.shape[1] * PAGE, device=q.device)
    slot = block_table[:, t // PAGE].clamp_min(0) * PAGE + t % PAGE  # [B, T]; -1 entries are masked below
    k = k_cache.view(-1, hkv, d)[slot]  # [B, T, Hkv, D]
    v = v_cache.view(-1, hkv, d)[slot]
    qg = q.view(b * hkv, hq // hkv, d)
    kt = k.permute(0, 2, 3, 1).reshape(b * hkv, d, -1)  # [B*Hkv, D, T]
    s = torch.bmm(qg, kt, out_dtype=torch.float32).view(b, hkv, hq // hkv, -1) * scale
    s = s.masked_fill((t[None, :] >= seq_lens[:, None])[:, None, None, :], float("-inf"))
    p = torch.softmax(s, dim=-1)
    return torch.einsum("bkgt,btkd->bkgd", p, v.float()).reshape(b, hq, d)


def make_inputs(shape=CANONICAL, seed=23):
    b, hq, hkv, max_pages, max_len = shape
    g = torch.Generator(device=DEV).manual_seed(seed)
    lens = torch.randint(1, max_len + 1, (b,), device=DEV, generator=g)
    pages = (lens + PAGE - 1) // PAGE
    pool = int(pages.sum()) + b  # every sequence's pages plus b spare pages, shuffled
    perm = torch.randperm(pool, device=DEV, generator=g)
    table = torch.full((b, max_pages), -1, device=DEV, dtype=torch.long)
    offsets = torch.cumsum(pages, 0) - pages
    for i in range(b):
        table[i, : pages[i]] = perm[offsets[i] : offsets[i] + pages[i]]
    q = (torch.rand(b, hq, DIM, device=DEV, generator=g) * 2 - 1).half()
    k = (torch.rand(pool, PAGE, hkv, DIM, device=DEV, generator=g) * 2 - 1).half()
    v = (torch.rand(pool, PAGE, hkv, DIM, device=DEV, generator=g) * 2 - 1).half()
    return q, k, v, table, lens, DIM ** -0.5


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
    print("eager matches torch.compile:", bool(((eager_out - compiled_out).abs() <= 3e-5 + 1e-3 * eager_out.abs()).all()))
    del eager_out, compiled_out
    print(f"eager {bench(forward, args):.3f} ms, torch.compile {bench(compiled, args):.3f} ms")
