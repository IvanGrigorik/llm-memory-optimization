"""Save additional PyTorch comparisons after a completed Softmax optimization.

Kept for existing launch scripts; the logic lives in kernelbench_compare.py.
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kernelbench_compare import compare  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    compare(parser.parse_args().run, expected_id='kernelbench_l1_23_softmax')


if __name__ == '__main__':
    main()
