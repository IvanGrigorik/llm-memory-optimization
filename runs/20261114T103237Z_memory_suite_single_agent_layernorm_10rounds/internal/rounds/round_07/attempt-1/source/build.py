"""Compile the editable CUDA header; emit an executable with a bound library hash."""
import argparse
import hashlib
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source-dir', type=Path, required=True)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--cuda-arch', required=True)
    args = parser.parse_args()
    source, binary = args.source_dir.resolve(), args.binary.resolve()
    project = next((p for p in source.parents if (p / '.venv-kernelbench/bin/python').is_file()), None)
    if project is None:
        raise RuntimeError('Install the project-local .venv-kernelbench PyTorch environment first')
    python = project / '.venv-kernelbench/bin/python'
    library = binary.with_suffix('.so')
    subprocess.run(['nvcc', '-O3', '-lineinfo', '-std=c++17', '-shared', '-Xcompiler', '-fPIC',
                    '-arch=' + args.cuda_arch, str(source / 'bridge.cu'), '-o', str(library)], check=True)
    digest = hashlib.sha256(library.read_bytes()).hexdigest()
    driver = source / 'driver.py'
    binary.write_text(
        f'#!{python}\n'
        'import hashlib, pathlib, runpy, sys\n'
        f'library = pathlib.Path({str(library)!r})\n'
        f'if hashlib.sha256(library.read_bytes()).hexdigest() != {digest!r}:\n'
        '    raise RuntimeError("Compiled CUDA library changed after build")\n'
        f'sys.argv = [{str(driver)!r}, "--library", str(library), *sys.argv[1:]]\n'
        f'runpy.run_path({str(driver)!r}, run_name="__main__")\n'
    )
    binary.chmod(0o755)


if __name__ == '__main__':
    main()
