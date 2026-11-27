#!/bin/bash
#SBATCH --partition=short
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail

: "${CHES_RAW_PATH:?Set CHES_RAW_PATH to the raw CHES HDF5 file}"
: "${CHES_PREPROCESSED_PATH:?Set CHES_PREPROCESSED_PATH to durable storage}"

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${UTLA_PYTHON:-python3}"
cd "${script_dir}/../../CHES-2025"
"${python_bin}" ches-preprocessing.py
