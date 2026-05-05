#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TEMPORAL_SUBMIT_SCRIPT="${ROOT_DIR}/scripts/slurm/submit_timeblind_temporal_extract.sh"
RERANKER_SUBMIT_SCRIPT="${ROOT_DIR}/scripts/slurm/submit_timeblind_reranker.sh"

RUN_NAME="${RUN_NAME:-vjepa-temporal-chain}"
RESUME_STAGES="${RESUME_STAGES:-1}"
INITIAL_DEPENDENCY_JOB_ID="${INITIAL_DEPENDENCY_JOB_ID:-}"
TEMPORAL_OUTPUT_FILE="${ROOT_DIR}/outputs/temporal/${RUN_NAME}/score_details.json"
MOLMO_SCORE_DETAILS_FILE="${MOLMO_SCORE_DETAILS_FILE:-${ROOT_DIR}/outputs/molmo2-smoke/molmo2-8b-independent-full-b200-r1/score_details.json}"
GLOBAL_RERANKER_RUN_NAME="${GLOBAL_RERANKER_RUN_NAME:-molmo2-8b-independent-temporal-reranker-delta-${RUN_NAME}}"
SCOPED_RERANKER_RUN_NAME="${SCOPED_RERANKER_RUN_NAME:-molmo2-8b-independent-temporal-reranker-delta-scoped-${RUN_NAME}}"
EXTRA_SBATCH_ARGS=("$@")

if ! [[ "${RESUME_STAGES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "RESUME_STAGES must be a positive integer, got: ${RESUME_STAGES}" >&2
  exit 2
fi

submit_and_capture_job_id() {
  local output
  output="$("$@")"
  printf '%s\n' "${output}" >&2
  awk '/Submitted batch job/ {print $4}' <<<"${output}" | tail -n 1
}

extract_job_ids=()
previous_job_id="${INITIAL_DEPENDENCY_JOB_ID}"

for stage in $(seq 1 "${RESUME_STAGES}"); do
  submit_cmd=(bash "${TEMPORAL_SUBMIT_SCRIPT}")
  if [[ -n "${previous_job_id}" ]]; then
    submit_cmd+=(--dependency="afterany:${previous_job_id}")
  fi
  submit_cmd+=("${EXTRA_SBATCH_ARGS[@]}")
  current_job_id="$(
    RUN_NAME="${RUN_NAME}" \
    submit_and_capture_job_id "${submit_cmd[@]}"
  )"
  extract_job_ids+=("${current_job_id}")
  previous_job_id="${current_job_id}"
done

final_extract_job_id="${previous_job_id}"
if [[ -z "${final_extract_job_id}" ]]; then
  echo "No extraction job was submitted." >&2
  exit 2
fi

global_reranker_job_id="$(
  RUN_NAME="${GLOBAL_RERANKER_RUN_NAME}" \
  CONTEXT_MODE="${CONTEXT_MODE:-delta_only}" \
  MOLMO_SCORE_DETAILS_FILE="${MOLMO_SCORE_DETAILS_FILE}" \
  VJEPA_SCORE_DETAILS_FILE="${TEMPORAL_OUTPUT_FILE}" \
  submit_and_capture_job_id bash "${RERANKER_SUBMIT_SCRIPT}" --dependency="afterok:${final_extract_job_id}"
)"
scoped_reranker_job_id="$(
  RUN_NAME="${SCOPED_RERANKER_RUN_NAME}" \
  CONTEXT_MODE="${CONTEXT_MODE:-delta_only}" \
  MOLMO_SCORE_DETAILS_FILE="${MOLMO_SCORE_DETAILS_FILE}" \
  VJEPA_SCORE_DETAILS_FILE="${TEMPORAL_OUTPUT_FILE}" \
  SPLIT_BY_ANSWER_TYPE=1 \
  SPLIT_BY_SPECIAL_YESNO_BUCKETS=1 \
  submit_and_capture_job_id bash "${RERANKER_SUBMIT_SCRIPT}" --dependency="afterok:${final_extract_job_id}"
)"

printf 'extract_job_ids=%s\n' "${extract_job_ids[*]}"
printf 'final_extract_job_id=%s\n' "${final_extract_job_id}"
printf 'global_reranker_job_id=%s\n' "${global_reranker_job_id}"
printf 'scoped_reranker_job_id=%s\n' "${scoped_reranker_job_id}"
