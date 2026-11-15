"""Preserve upstream RMSNorm task identity and the immutable numerical contract."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from memopt.config import load_config
from memopt.harness import Harness
from memopt.schemas import load_benchmark

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT / 'benchmarks/kernelbench/rmsnorm'
MANIFEST = ROOT / 'benchmarks/manifests/kernelbench_rmsnorm.yaml'


def driver():
    spec = importlib.util.spec_from_file_location('rmsnorm_driver', DIRECTORY / 'driver.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_rmsnorm_preserves_pinned_reference_and_canonical_shape():
    provenance = json.loads((DIRECTORY / 'provenance.json').read_text())
    upstream = ROOT / 'third_party/KernelBench/KernelBench/level1/36_RMSNorm_.py'
    assert hashlib.sha256((DIRECTORY / 'reference.py').read_bytes()).hexdigest() == provenance['reference_sha256']
    if upstream.is_file():
        assert upstream.read_bytes() == (DIRECTORY / 'reference.py').read_bytes()
    tree = ast.parse((DIRECTORY / 'reference.py').read_text())
    constants = {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    shape = [constants['batch_size'], constants['features'], constants['dim1'], constants['dim2']]
    assert shape == provenance['canonical_shape'] == [112, 64, 512, 512]
    module = driver()
    assert list(module.CANONICAL_SHAPE) == shape
    assert module.shape_for_size(module.CANONICAL_INNER) == (112, 64, 512 * 512)


def test_rmsnorm_manifest_cases_match_the_driver():
    spec = load_benchmark(MANIFEST)
    module = driver()
    assert spec['editable_paths'] == ['kernel.cuh'] and spec['kernel_name'] == 'rmsnorm_kernel'
    assert (spec['atol'], spec['rtol']) == (module.ATOL, module.RTOL)
    assert [case['size'] for case in spec['performance_cases']] == [module.CANONICAL_INNER]
    for case in spec['correctness_cases']:
        module.shape_for_size(case['size'])
    # Constant and tiny-magnitude data and the odd/wide feature counts are fixed by size, so held-out seeds keep them.
    sizes = {case['size'] for case in spec['correctness_cases']}
    assert {module.CANONICAL_INNER, 1, 7, 1000, 4097, 65536} <= sizes
    assert {module.shape_for_size(size)[1] for size in sizes} >= {5, 33, 64, 256}
    # Racecheck and synccheck use the last case: keep a multi-block-sized ragged row there.
    assert spec['correctness_cases'][-1]['size'] == 300007
    with pytest.raises(ValueError):
        module.shape_for_size(12345)


def test_rmsnorm_seed_declares_its_kernel_and_contract_states_the_build():
    spec = load_benchmark(MANIFEST)
    seed = (DIRECTORY / 'kernel.cuh').read_text()
    assert '__global__ void rmsnorm_kernel(' in seed and 'inline void launch_rmsnorm(' in seed
    assert 'launch_rmsnorm(' in (DIRECTORY / 'bridge.cu').read_text()
    assert 'nvcc -O3' in spec['contract']['build'] and 'eps must be inside' in spec['contract']['input_generation']
    assert (DIRECTORY / 'build.py').read_bytes() == (ROOT / 'benchmarks/kernelbench/softmax/build.py').read_bytes()


def test_rmsnorm_command_contract_and_five_round_configuration():
    spec = load_benchmark(MANIFEST)
    config = load_config(ROOT / 'configs/kernelbench_rmsnorm_strategy.yaml')
    assert config['limits']['max_rounds'] == 5 and config['limits']['max_wall_minutes'] is None
    assert config['sanitizer'] == 'required' and config['strategy_guidance']['source'] == 'memory_optimization_strategy.json'
    assert config['model']['stream'] is True and config['model']['timeout'] == 120
    harness = Harness(spec, config)
    for mode in ['check', 'time', 'profile']:
        for case in spec['correctness_cases'] + spec['performance_cases']:
            command = harness.command('/tmp/rmsnorm-kernel', mode, case)
            assert command[command.index('--size') + 1] == str(case['size'])
            assert command[command.index('--seed') + 1] == str(case['seed'])
