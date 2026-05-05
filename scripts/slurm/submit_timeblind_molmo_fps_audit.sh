#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUBMIT_SCRIPT="${ROOT_DIR}/scripts/slurm/submit_timeblind_safe_baseline.sh"

FPS_VALUES="${FPS_VALUES:-4 8 16 32}"
LIMIT_INSTANCES="${LIMIT_INSTANCES:-25}"
BACKEND="${BACKEND:-molmo2}"
MODEL_ID="${MODEL_ID:-allenai/Molmo2-8B}"
DECISION_POLICY="${DECISION_POLICY:-pairwise-margin}"
RUN_NAME_PREFIX="${RUN_NAME_PREFIX:-molmo2-8b-pairwise-margin-fps-audit}"

timestamp="$(date +%Y%m%d-%H%M%S)"

for fps in ${FPS_VALUES}; do
  fps_tag="${fps//./p}"
  run_name="${RUN_NAME_PREFIX}-fps${fps_tag}-limit${LIMIT_INSTANCES}-${timestamp}"
  job_name="tb-molmo-fps${fps_tag}"
  output="$(
    BACKEND="${BACKEND}" \
    MODEL_ID="${MODEL_ID}" \
    DECISION_POLICY="${DECISION_POLICY}" \
    LIMIT_INSTANCES="${LIMIT_INSTANCES}" \
    MAX_FPS="${fps}" \
    RUN_NAME="${run_name}" \
    bash "${SUBMIT_SCRIPT}" --job-name="${job_name}" "$@"
  )"
  printf '%s\n' "${output}"
done
