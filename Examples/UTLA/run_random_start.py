"""Run one clean EM1-to-Power1 random-encoder initialization seed."""

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', required=True, type=int, choices=range(42, 50))
    parser.add_argument('--data-root', required=True, type=Path)
    parser.add_argument('--work-root', required=True, type=Path)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run inside a Slurm GPU job')
    run_root = args.work_root.resolve() / f'random-start-{args.seed}_{os.environ["SLURM_JOB_ID"]}'
    code = ROOT / 'random-start'
    subprocess.run([
        sys.executable, str(code / 'run.py'),
        '--data-root', str(args.data_root.resolve()),
        '--source-model', str(code / 'models/source_native.pth'),
        '--output', str(run_root), '--variant', 'clean_adapt', '--seed', str(args.seed),
    ], check=True)
    subprocess.run([
        sys.executable, str(code / 'evaluate_attack.py'),
        '--data-root', str(args.data_root.resolve()),
        '--run-root', str(run_root), '--seed', str(args.seed),
    ], check=True)
    print('RANDOM_START_COMPLETE', args.seed, run_root)


if __name__ == '__main__':
    main()
