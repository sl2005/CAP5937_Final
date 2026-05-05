#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SBATCH_BIN="/opt/slurm/bin/sbatch"
SCRIPT_PATH="${ROOT_DIR}/scripts/slurm/run_timeblind_temporal_extract.sbatch"

mkdir -p "${ROOT_DIR}/outputs/slurm"

exec "${SBATCH_BIN}" "$@" "${SCRIPT_PATH}"
