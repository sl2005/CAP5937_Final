#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SUBMIT_SCRIPT="${ROOT_DIR}/scripts/slurm/submit_timeblind_safe_baseline.sh"

MODEL_IDS="${MODEL_IDS:-allenai/Molmo2-4B allenai/Molmo2-8B}"
FPS_VALUES="${FPS_VALUES:-4 8 16 32}"
LIMIT_INSTANCES="${LIMIT_INSTANCES:-25}"
BACKEND="${BACKEND:-molmo2}"
DECISION_POLICY="${DECISION_POLICY:-pairwise-margin}"
RUN_NAME_PREFIX="${RUN_NAME_PREFIX:-molmo-model-fps-matrix}"

model_tag() {
  case "$1" in
    *Molmo2-4B) printf '4b' ;;
    *Molmo2-8B) printf '8b' ;;
    *)
      local sanitized="${1##*/}"
      sanitized="${sanitized//[^A-Za-z0-9]/-}"
      printf '%s' "${sanitized,,}"
      ;;
  esac
}

timestamp="$(date +%Y%m%d-%H%M%S)"

for model_id in ${MODEL_IDS}; do
  tag="$(model_tag "${model_id}")"
  for fps in ${FPS_VALUES}; do
    fps_tag="${fps//./p}"
    run_name="${RUN_NAME_PREFIX}-${tag}-fps${fps_tag}-limit${LIMIT_INSTANCES}-${timestamp}"
    job_name="tb-molmo-${tag}-fps${fps_tag}"
    output="$(
      BACKEND="${BACKEND}" \
      MODEL_ID="${model_id}" \
      DECISION_POLICY="${DECISION_POLICY}" \
      LIMIT_INSTANCES="${LIMIT_INSTANCES}" \
      MAX_FPS="${fps}" \
      RUN_NAME="${run_name}" \
      bash "${SUBMIT_SCRIPT}" --job-name="${job_name}" "$@"
    )"
    printf '%s\n' "${output}"
  done
done
