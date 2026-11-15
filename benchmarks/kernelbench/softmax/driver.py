"""Immutable PyTorch reference, input generation, full-output checks and timing.

Canonical performance case: KernelBench level1/23_Softmax.py, 4096x393216 FP32.
Smaller shapes are additional correctness/sanitizer cases, not benchmark scores.
"""
import argparse
import ctypes
import importlib.util
import json
import math
from pathlib import Path
import statistics

CANONICAL_ROWS = 4096
CANONICAL_COLS = 393216
ATOL = 1e-9
RTOL = 1e-4


def shape_for_size(size):
    if size == CANONICAL_COLS:
        return CANONICAL_ROWS, CANONICAL_COLS
    if size in (513, 1024, 4097):
        return 17, size
    raise ValueError('Unsupported case size')


def sample_indices(total, limit=2048):
    count = min(total, limit)
    return [0] if count == 1 else [i * (total - 1) // (count - 1) for i in range(count)]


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
    torch.set_grad_enabled(False)
    torch.manual_seed(args.seed)
    device = torch.device('cuda:0')
    x = torch.rand((rows, cols), dtype=torch.float32, device=device)
    distribution = 'uniform_0_1'
    if args.size != CANONICAL_COLS:
        if args.seed % 3 == 0:
            x.mul_(200).sub_(100)
            distribution = 'uniform_minus100_100'
        elif args.seed % 3 == 1:
            x.fill_(3.0)
            distribution = 'constant_3'
        else:
            x = torch.randn((rows, cols), dtype=torch.float32, device=device) * 25
            distribution = 'normal_scaled25'
    y = torch.empty_like(x)
    lib = ctypes.CDLL(str(args.library.resolve()))
    launch = lib.memopt_softmax
    launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64]
    launch.restype = ctypes.c_int
    stream = torch.cuda.current_stream()

    def candidate():
        status = launch(x.data_ptr(), y.data_ptr(), rows, cols, stream.cuda_stream)
        if status:
            raise RuntimeError(f'CUDA launch failed with error {status}')

    def sample(function):
        start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        result = function()
        stop.record(stream)
        stop.synchronize()
        return start.elapsed_time(stop), result

    if args.mode == 'check':
        spec = importlib.util.spec_from_file_location('immutable_kernelbench_reference', Path(__file__).with_name('reference.py'))
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        model = reference.Model(*reference.get_init_inputs()).to(device).eval()
        original_input = x.clone()
        expected = model(x)
        y.fill_(float('nan'))
        candidate()
        torch.cuda.synchronize()
        correct = True
        max_abs_error = 0.0
        max_row_sum_error = 0.0
        # Check every cell in bounded chunks: avoid additional 6 GiB temporaries.
        for first in range(0, rows, 32):
            actual = y[first:first + 32]
            target = expected[first:first + 32]
            difference = (actual - target).abs()
            correct &= bool(torch.isfinite(actual).all().item())
            correct &= bool((difference <= ATOL + RTOL * target.abs()).all().item())
            correct &= bool(torch.equal(x[first:first + 32], original_input[first:first + 32]))
            max_abs_error = max(max_abs_error, difference.max().item())
            row_error = (actual.sum(dim=1) - 1).abs().max().item()
            max_row_sum_error = max(max_row_sum_error, row_error)
            correct &= bool(row_error <= 1e-4)
        indices = torch.tensor(sample_indices(y.numel()), dtype=torch.int64, device=device)
        values = y.flatten()[indices].tolist()
        values = [v if math.isfinite(v) else None for v in values]
        print(json.dumps({'correct': correct, 'rows': rows, 'cols': cols, 'checked_cells': y.numel(),
                          'distribution': distribution, 'max_abs_error': max_abs_error,
                          'max_row_sum_error': max_row_sum_error, 'outputs': values}, allow_nan=False))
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
        def pytorch():
            return torch.softmax(x, dim=1)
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
