"""Additions for scripts/memory_suite2_compare.py so it can also compare memory-suite-3 runs.

Paste the branches below into reference() and matches() in scripts/memory_suite2_compare.py. Everything else in that
script (load(), timing, torch.compile comparison) works unchanged because every new benchmark folder exposes the same
torch_version.py API: forward(), compiled, make_inputs(shape, seed), CANONICAL and SMALL.
For spmv_patterns, CANONICAL is the power-law matrix; loop over torch_version.PATTERNS to compare all four.
"""
import torch

DEV = "cuda"


def reference_suite3(name, args):
    """Float64 references on the SMALL shapes (add these branches to reference())."""
    if name in ("spmv_patterns", "spmv_banded", "spmv_uniform", "spmv_road"):
        a, x = args
        return (a.to_dense().double() @ x.double()).float()
    if name == "spmm":
        a, b = args
        return (a.to_dense().double() @ b.double()).float()
    if name == "stencil3d":
        u, steps = args
        v = u.double().clone()
        for _ in range(steps):
            w = v.clone()
            w[1:-1, 1:-1, 1:-1] = 0.5 * v[1:-1, 1:-1, 1:-1] + (
                v[1:-1, 1:-1, :-2] + v[1:-1, 1:-1, 2:] + v[1:-1, :-2, 1:-1] + v[1:-1, 2:, 1:-1]
                + v[:-2, 1:-1, 1:-1] + v[2:, 1:-1, 1:-1]) / 12.0
            v = w
        return v
    if name == "embedding_bag":
        table, idx, offsets = args
        out = torch.zeros(offsets.numel() - 1, table.shape[1], dtype=torch.float64, device=table.device)
        bag_of = torch.repeat_interleave(torch.arange(offsets.numel() - 1, device=table.device), offsets.diff())
        return out.index_add_(0, bag_of, table[idx].double())
    raise KeyError(name)


def matches_suite3(name, got, ref):
    """Add to matches(): the stencil uses a tolerance, the others are exact by construction of the values."""
    if name == "stencil3d":
        return bool(((got.double() - ref).abs() <= 1e-5 + 1e-5 * ref.abs()).all())
    return torch.equal(got.double().cpu(), ref.double().cpu())
