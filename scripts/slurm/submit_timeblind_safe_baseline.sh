#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SBATCH_BIN="/opt/slurm/bin/sbatch"
SCRIPT_PATH="${ROOT_DIR}/scripts/slurm/run_molmo2_smoke.sbatch"

mkdir -p "${ROOT_DIR}/outputs/slurm"

exec env \
  BACKEND="${BACKEND:-molmo2}" \
  MODEL_ID="${MODEL_ID:-allenai/Molmo2-4B}" \
  DECISION_POLICY="${DECISION_POLICY:-pairwise-margin}" \
  MAX_FPS="${MAX_FPS:-32}" \
  RUN_NAME="${RUN_NAME:-molmo2-4b-32fps-pairwise-margin-$(date +%Y%m%d-%H%M%S)}" \
  "${SBATCH_BIN}" "$@" "${SCRIPT_PATH}"
