"""Preserve upstream Softmax task identity and the immutable numerical contract."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

from memopt.config import load_config
from memopt.harness import Harness
from memopt.schemas import load_benchmark

ROOT = Path(__file__).resolve().parents[1]


def test_full_size_sample_indices_never_round_past_tensor_end():
    spec = importlib.util.spec_from_file_location('softmax_driver', ROOT / 'benchmarks/kernelbench/softmax/driver.py')
    driver = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    indices = driver.sample_indices(4096 * 393216)
    assert len(indices) == 2048
    assert indices[0] == 0
    assert indices[-1] == 1_610_612_735
    assert all(type(i) is int and 0 <= i < 4096 * 393216 for i in indices)
    assert indices == sorted(set(indices))


def test_softmax_preserves_pinned_reference_and_canonical_performance_shape():
    directory = ROOT / 'benchmarks/kernelbench/softmax'
    provenance = json.loads((directory / 'provenance.json').read_text())
    assert hashlib.sha256((directory / 'reference.py').read_bytes()).hexdigest() == provenance['reference_sha256']
    tree = ast.parse((directory / 'reference.py').read_text())
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    assert [constants['batch_size'], constants['dim']] == provenance['canonical_shape'] == [4096, 393216]
    spec = load_benchmark(ROOT / 'benchmarks/manifests/kernelbench_softmax.yaml')
    assert spec['editable_paths'] == ['kernel.cuh']
    assert spec['kernel_name'] == 'softmax_kernel'
    assert len(spec['performance_cases']) == 1
    assert spec['performance_cases'][0]['size'] == constants['dim']
    assert any(case['size'] == constants['dim'] for case in spec['correctness_cases'])
    # Probabilities are around 1/393216: a generic 1e-5 absolute tolerance
    # would erroneously allow an all-zero candidate.
    assert spec['atol'] < 0.001 / constants['dim']


def test_softmax_command_contract_and_unlimited_five_round_configuration():
    spec = load_benchmark(ROOT / 'benchmarks/manifests/kernelbench_softmax.yaml')
    config = load_config(ROOT / 'configs/kernelbench_softmax_strategy.yaml')
    assert config['limits']['max_rounds'] == 5
    assert config['limits']['max_wall_minutes'] is None
    assert config['sanitizer'] == 'required'
    assert config['strategy_guidance']['source'] == 'memory_optimization_strategy.json'
    harness = Harness(spec, config)
    for mode in ['check', 'time', 'profile']:
        for case in spec['correctness_cases'] + spec['performance_cases']:
            command = harness.command('/tmp/softmax-kernel', mode, case)
            assert command[command.index('--size') + 1] == str(case['size'])
            assert command[command.index('--seed') + 1] == str(case['seed'])
