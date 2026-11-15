"""Immutable PyTorch reference, input generation, full-output checks and timing.

Canonical performance case: KernelBench level1/40_LayerNorm.py, a 16 x 64 x 256 x 256
FP32 tensor normalized over its last three dimensions, i.e. 16 rows of 4194304.
Smaller shapes are additional correctness/sanitizer cases, not benchmark scores.
"""
import argparse
import ctypes
import importlib.util
import json
import math
from pathlib import Path
import statistics

CANONICAL_SHAPE = (16, 64, 256, 256)
CANONICAL_ROWS = 16
CANONICAL_COLS = 64 * 256 * 256
ATOL = 1e-4
RTOL = 1e-4
EPS = 1e-5
# Supplementary correctness shapes, keyed by case size (columns per row).
SMALL_ROWS = {7: 2, 1000: 5, 4097: 3, 65536: 4, 300007: 3}


def shape_for_size(size):
    if size == CANONICAL_COLS:
        return CANONICAL_ROWS, CANONICAL_COLS
    if size in SMALL_ROWS:
        return SMALL_ROWS[size], size
    raise ValueError('Unsupported case size')


def sample_indices(total, limit=2048):
    count = min(total, limit)
    return [0] if count == 1 else [i * (total - 1) // (count - 1) for i in range(count)]


def load_reference():
    spec = importlib.util.spec_from_file_location('immutable_kernelbench_reference', Path(__file__).with_name('reference.py'))
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    return reference


def main():
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--mode', choices=['check', 'time', 'profile', 'compare'], default='check')
    parser.add_argument('--size', type=int, default=CANONICAL_COLS)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--samples', type=int, default=20)
    args = parser.parse_args()
    if args.warmups < 0 or args.samples < 1:
        raise ValueError('Invalid timing counts')
    rows, cols = shape_for_size(args.size)
    canonical = args.size == CANONICAL_COLS
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = torch.device('cuda:0')
    reference = load_reference()
    if canonical:
        # Upstream task: default nn.LayerNorm affine parameters (ones and zeros).
        model = reference.Model(*reference.get_init_inputs()).to(device).eval()
        weight, bias = model.ln.weight.detach(), model.ln.bias.detach()
        x = torch.rand(CANONICAL_SHAPE, dtype=torch.float32, device=device).view(rows, cols)
        distribution = 'uniform_0_1'
    else:
        # Random affine parameters make a kernel that ignores weight or bias fail.
        model = None
        weight = torch.randn(cols, dtype=torch.float32, device=device)
        bias = torch.randn(cols, dtype=torch.float32, device=device)
        if cols == 1000:
            x = torch.full((rows, cols), 3.0, dtype=torch.float32, device=device)
            distribution = 'constant_3'
        elif cols == 65536:
            # A large common offset breaks variance = E[x^2] - E[x]^2 in FP32.
            x = torch.randn((rows, cols), dtype=torch.float32, device=device) + 50.0
            distribution = 'normal_offset50'
        elif args.seed % 2:
            x = torch.rand((rows, cols), dtype=torch.float32, device=device) * 200 - 100
            distribution = 'uniform_minus100_100'
        else:
            x = torch.randn((rows, cols), dtype=torch.float32, device=device) * 25
            distribution = 'normal_scaled25'
    y = torch.empty_like(x)
    lib = ctypes.CDLL(str(args.library.resolve()))
    launch = lib.memopt_layernorm
    launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                       ctypes.c_int, ctypes.c_longlong, ctypes.c_float, ctypes.c_uint64]
    launch.restype = ctypes.c_int
    stream = torch.cuda.current_stream()

    def candidate():
        status = launch(x.data_ptr(), weight.data_ptr(), bias.data_ptr(), y.data_ptr(),
                        rows, cols, EPS, stream.cuda_stream)
        if status:
            raise RuntimeError(f'CUDA launch failed with error {status}')

    def expected_output():
        if model is not None:
            return model(x.view(CANONICAL_SHAPE)).view(rows, cols)
        return torch.nn.functional.layer_norm(x, (cols,), weight, bias, EPS)

    def sample(function):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        result = function()
        stop.record(stream)
        stop.synchronize()
        return start.elapsed_time(stop), result

    if args.mode == 'check':
        originals = [tensor.clone() for tensor in (x, weight, bias)]
        expected = expected_output()
        y.fill_(float('nan'))
        candidate()
        torch.cuda.synchronize()
        difference = (y - expected).abs()
        correct = bool(torch.isfinite(y).all().item())
        correct &= bool((difference <= ATOL + RTOL * expected.abs()).all().item())
        correct &= all(torch.equal(now, before) for now, before in zip((x, weight, bias), originals))
        indices = torch.tensor(sample_indices(y.numel()), dtype=torch.int64, device=device)
        values = y.flatten()[indices].tolist()
        values = [v if math.isfinite(v) else None for v in values]
        print(json.dumps({'correct': correct, 'rows': rows, 'cols': cols, 'checked_cells': y.numel(),
                          'distribution': distribution, 'max_abs_error': difference.max().item(),
                          'outputs': values}, allow_nan=False))
    elif args.mode == 'profile':
        candidate()
        torch.cuda.synchronize()
        print(json.dumps({'profile_launches': 1, 'rows': rows, 'cols': cols}))
    elif args.mode == 'time':
        for _ in range(args.warmups):
            candidate()
        torch.cuda.synchronize()
        times = [sample(candidate)[0] for _ in range(args.samples)]
        print(json.dumps({'samples_ms': times, 'rows': rows, 'cols': cols}))
    else:
        # Additional final PyTorch comparison. Main acceptance compares CUDA
        # candidates with the immutable CUDA seed, not with PyTorch's library.
        pytorch = expected_output
        for _ in range(args.warmups):
            candidate()
            pytorch()
        torch.cuda.synchronize()
        cuda_times, torch_times = [], []
        for i in range(args.samples):
            for label, function in ([('cuda', candidate), ('torch', pytorch)] if i % 2 == 0
                                    else [('torch', pytorch), ('cuda', candidate)]):
                ms, result = sample(function)
                (cuda_times if label == 'cuda' else torch_times).append(ms)
                del result
        print(json.dumps({'rows': rows, 'cols': cols, 'cuda_samples_ms': cuda_times,
                          'pytorch_samples_ms': torch_times,
                          'speedup_vs_pytorch': statistics.median(torch_times) / statistics.median(cuda_times),
                          'timing_method': 'CUDA events; preallocated CUDA output; PyTorch includes its normal output allocation',
                          'torch_version': torch.__version__}))


if __name__ == '__main__':
    main()
