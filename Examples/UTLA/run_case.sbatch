#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

: "${UTLA_CASE:?Set UTLA_CASE to an ID from cases.json, or random-start-42 through random-start-49}"
: "${UTLA_DATA_ROOT:?Set UTLA_DATA_ROOT to the parent of the dataset directories}"
: "${UTLA_WORK_ROOT:?Set UTLA_WORK_ROOT to durable scratch storage}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${UTLA_PYTHON:-python3}"
if [[ "${UTLA_CASE}" =~ ^random-start-(4[2-9])$ ]]; then
    "${python_bin}" "${script_dir}/run_random_start.py" \
        --seed "${BASH_REMATCH[1]}" --data-root "${UTLA_DATA_ROOT}" \
        --work-root "${UTLA_WORK_ROOT}"
else
    "${python_bin}" "${script_dir}/run_case.py" \
        --case "${UTLA_CASE}" --data-root "${UTLA_DATA_ROOT}" \
        --work-root "${UTLA_WORK_ROOT}"
fi
