"""Dispatch source preparation or attack for one parameterized public transfer route."""

import argparse
import os
import subprocess
import sys

from show_route_command import commands


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', required=True, choices=('source', 'attack'))
    parser.add_argument('--route', required=True)
    parser.add_argument('--source-device', required=True, type=int)
    parser.add_argument('--target-device', required=True, type=int)
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run source preparation and attack inside a Slurm GPU job')
    try:
        directory, source_command, attack_command = commands(
            args.route, args.source_device, args.target_device
        )
    except ValueError as error:
        parser.error(str(error))
    command = source_command if args.phase == 'source' else attack_command
    environment = os.environ.copy()
    environment.setdefault('MPLBACKEND', 'Agg')
    subprocess.run([sys.executable, *command], cwd=directory, env=environment, check=True)


if __name__ == '__main__':
    main()
