"""Immutable PyTorch reference, input generation, full-output checks and timing.

Canonical performance case: KernelBench level1/36_RMSNorm_.py, a 112 x 64 x 512 x 512
FP32 tensor normalized over its features dimension (dim 1). The native interface
views it as batch x features x inner = 112 x 64 x 262144.
Smaller shapes are additional correctness/sanitizer cases, not benchmark scores.
"""
import argparse
import ctypes
import importlib.util
import json
import math
from pathlib import Path
import statistics

CANONICAL_SHAPE = (112, 64, 512, 512)
CANONICAL_BATCH = 112
CANONICAL_FEATURES = 64
CANONICAL_INNER = 512 * 512
ATOL = 1e-4
RTOL = 1e-4
EPS = 1e-5
# Supplementary correctness shapes, keyed by case size (inner elements): (batch, features).
SMALL_SHAPES = {1: (3, 64), 7: (2, 5), 1000: (4, 64), 4097: (3, 33), 65536: (2, 256), 300007: (2, 64)}


def shape_for_size(size):
    if size == CANONICAL_INNER:
        return CANONICAL_BATCH, CANONICAL_FEATURES, CANONICAL_INNER
    if size in SMALL_SHAPES:
        return (*SMALL_SHAPES[size], size)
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
    parser.add_argument('--size', type=int, default=CANONICAL_INNER)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--warmups', type=int, default=10)
    parser.add_argument('--samples', type=int, default=20)
    args = parser.parse_args()
    if args.warmups < 0 or args.samples < 1:
        raise ValueError('Invalid timing counts')
    batch, features, inner = shape_for_size(args.size)
    canonical = args.size == CANONICAL_INNER
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = torch.device('cuda:0')
    reference = load_reference()
    model = reference.Model(features, EPS).to(device).eval()
    if canonical:
        x = torch.rand(CANONICAL_SHAPE, dtype=torch.float32, device=device).view(batch, features, inner)
        distribution = 'uniform_0_1'
    elif inner == 1000:
        x = torch.full((batch, features, inner), 3.0, dtype=torch.float32, device=device)
        distribution = 'constant_3'
    elif inner == 4097:
        # Mean square far below eps: eps must be added inside the square root.
        x = torch.randn((batch, features, inner), dtype=torch.float32, device=device) * 1e-3
        distribution = 'normal_scaled1e-3'
    elif args.seed % 2:
        x = torch.rand((batch, features, inner), dtype=torch.float32, device=device) * 200 - 100
        distribution = 'uniform_minus100_100'
    else:
        x = torch.randn((batch, features, inner), dtype=torch.float32, device=device) * 25
        distribution = 'normal_scaled25'
    y = torch.empty_like(x)
    lib = ctypes.CDLL(str(args.library.resolve()))
    launch = lib.memopt_rmsnorm
    launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                       ctypes.c_longlong, ctypes.c_float, ctypes.c_uint64]
    launch.restype = ctypes.c_int
    stream = torch.cuda.current_stream()

    def candidate():
        status = launch(x.data_ptr(), y.data_ptr(), batch, features, inner, EPS, stream.cuda_stream)
        if status:
            raise RuntimeError(f'CUDA launch failed with error {status}')

    def expected_output():
        return model(x.view(CANONICAL_SHAPE) if canonical else x).view(batch, features, inner)

    def sample(function):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        result = function()
        stop.record(stream)
        stop.synchronize()
        return start.elapsed_time(stop), result

    if args.mode == 'check':
        # The canonical tensor is 7.5 GiB: keep the pristine copy on the host and
        # compare one batch at a time to bound GPU memory.
        original = x.cpu()
        expected = expected_output()
        y.fill_(float('nan'))
        candidate()
        torch.cuda.synchronize()
        correct, max_error = True, 0.0
        for b in range(batch):
            difference = (y[b] - expected[b]).abs()
            correct &= bool(torch.isfinite(y[b]).all().item())
            correct &= bool((difference <= ATOL + RTOL * expected[b].abs()).all().item())
            max_error = max(max_error, difference.max().item())
            correct &= torch.equal(x[b].cpu(), original[b])
        indices = torch.tensor(sample_indices(y.numel()), dtype=torch.int64, device=device)
        values = y.flatten()[indices].tolist()
        values = [v if math.isfinite(v) else None for v in values]
        print(json.dumps({'correct': correct, 'batch': batch, 'features': features, 'inner': inner,
                          'checked_cells': y.numel(), 'distribution': distribution,
                          'max_abs_error': max_error, 'outputs': values}, allow_nan=False))
    elif args.mode == 'profile':
        candidate()
        torch.cuda.synchronize()
        print(json.dumps({'profile_launches': 1, 'batch': batch, 'features': features, 'inner': inner}))
    elif args.mode == 'time':
        for _ in range(args.warmups):
            candidate()
        torch.cuda.synchronize()
        times = [sample(candidate)[0] for _ in range(args.samples)]
        print(json.dumps({'samples_ms': times, 'batch': batch, 'features': features, 'inner': inner}))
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
        print(json.dumps({'batch': batch, 'features': features, 'inner': inner,
                          'cuda_samples_ms': cuda_times, 'pytorch_samples_ms': torch_times,
                          'speedup_vs_pytorch': statistics.median(torch_times) / statistics.median(cuda_times),
                          'timing_method': 'CUDA events; preallocated CUDA output; PyTorch includes its normal output allocation',
                          'torch_version': torch.__version__}))


if __name__ == '__main__':
    main()
