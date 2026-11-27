#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -euo pipefail

: "${UTLA_CASE:?Set UTLA_CASE to one ID from cases.json}"
: "${UTLA_DATA_ROOT:?Set UTLA_DATA_ROOT to the parent of the public dataset directories}"
: "${UTLA_WORK_ROOT:?Set UTLA_WORK_ROOT to durable scratch storage}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${UTLA_PYTHON:-python3}"
output_dir="${UTLA_WORK_ROOT}/${UTLA_CASE}_${SLURM_JOB_ID}"
mkdir -p "${output_dir}"
"${python_bin}" "${script_dir}/reproduce_nge.py" \
    --case "${UTLA_CASE}" --data-root "${UTLA_DATA_ROOT}" \
    --device cuda --output "${output_dir}/result.json"
