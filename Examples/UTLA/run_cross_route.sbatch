#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

: "${UTLA_PHASE:?Set UTLA_PHASE to source or attack}"
: "${UTLA_ROUTE:?Set UTLA_ROUTE to a route from show_route_command.py --list}"
: "${UTLA_SOURCE_DEVICE:?Set UTLA_SOURCE_DEVICE to a valid source device ID}"
: "${UTLA_TARGET_DEVICE:?Set UTLA_TARGET_DEVICE to a valid target device ID}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${UTLA_PYTHON:-python3}"
"${python_bin}" "${script_dir}/run_cross_route.py" \
    --phase "${UTLA_PHASE}" --route "${UTLA_ROUTE}" \
    --source-device "${UTLA_SOURCE_DEVICE}" --target-device "${UTLA_TARGET_DEVICE}"
