#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

: "${UTLA_FAMILY:?Set UTLA_FAMILY to a transfer family from run_try_case.py --list}"
: "${UTLA_SOURCE_DEVICE:?Set UTLA_SOURCE_DEVICE to an integer from 1 through 8}"
: "${UTLA_TARGET_DEVICE:?Set UTLA_TARGET_DEVICE to an integer from 1 through 8}"
: "${UTLA_DATA_ROOT:?Set UTLA_DATA_ROOT to the dataset root}"
: "${UTLA_WORK_ROOT:?Set UTLA_WORK_ROOT to durable scratch storage}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${UTLA_PYTHON:-python3}"
"${python_bin}" "${script_dir}/run_try_case.py" \
    --family "${UTLA_FAMILY}" --source-device "${UTLA_SOURCE_DEVICE}" \
    --target-device "${UTLA_TARGET_DEVICE}" --data-root "${UTLA_DATA_ROOT}" \
    --work-root "${UTLA_WORK_ROOT}"
