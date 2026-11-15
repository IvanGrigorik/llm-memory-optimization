"""Save additional PyTorch comparisons after a completed KernelBench optimization.

These are separate post-run GPU invocations, not the controller's paired
measurements against round 0 or its recorded execution budget. The benchmark's
first performance case is compared for round 0 (the original) and the best round.
Both results are saved in best/: pytorch_comparison_baseline.json and
pytorch_comparison.json.
"""
import argparse
import json
from pathlib import Path

from memopt.harness import run_command


def compare(run: Path, expected_id: str | None = None):
    run = run.resolve()
    state = json.loads((run / 'internal/checkpoint.json').read_text())
    benchmark = state['spec']['id']
    if not benchmark.startswith('kernelbench_') or (expected_id and benchmark != expected_id):
        raise ValueError(f'PyTorch comparison does not support benchmark {benchmark}')
    if state['status'] != 'complete':
        raise ValueError('PyTorch comparison requires a completed run')
    case = state['spec']['performance_cases'][0]
    rounds = state['rounds']
    for label, version in [('baseline', rounds[0]), ('best', rounds[state['best']])]:
        process = run_command([version['binary'], '--mode', 'compare', '--size', str(case['size']),
                               '--seed', str(case['seed']), '--warmups', '5', '--samples', '20'],
                              timeout=state['config']['timeouts']['timing'])
        path = run / 'best' / ('pytorch_comparison.json' if label == 'best' else 'pytorch_comparison_baseline.json')
        path.parent.mkdir(exist_ok=True)
        if process['returncode'] or process['timed_out']:
            result = {'status': 'failed', 'process': process}
        else:
            result = {'status': 'passed', **json.loads(process['stdout'].strip().splitlines()[-1])}
        result.update(round=version['name'], source_hash=version['source_hash'],
                      separate_from_optimization_budget=True, additional_gpu_invocations=1)
        path.write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps({'comparison': label, 'status': result['status'],
                          'speedup_vs_pytorch': result.get('speedup_vs_pytorch'), 'path': str(path)}), flush=True)
        if result['status'] != 'passed':
            raise RuntimeError('PyTorch comparison failed; inspect ' + str(path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    compare(parser.parse_args().run)


if __name__ == '__main__':
    main()
