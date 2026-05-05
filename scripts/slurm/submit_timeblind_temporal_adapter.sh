#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
EXTRACT_SCRIPT="${ROOT_DIR}/scripts/slurm/run_timeblind_temporal_adapter_extract.sbatch"
TRAIN_SCRIPT="${ROOT_DIR}/scripts/slurm/run_timeblind_temporal_adapter.sbatch"

MODEL_ID="${MODEL_ID:-allenai/Molmo2-4B}"
MAX_FPS="${MAX_FPS:-32}"
ADAPTER_MAX_FRAMES="${ADAPTER_MAX_FRAMES:-96}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
NUM_HEADS="${NUM_HEADS:-4}"
NUM_EPOCHS="${NUM_EPOCHS:-80}"
RUN_PREFIX="${RUN_PREFIX:-molmo2-4b-32fps-temporal-adapter}"
FEATURE_RUN_NAME="${FEATURE_RUN_NAME:-${RUN_PREFIX}-features}"
ADAPTER_RUN_NAME="${ADAPTER_RUN_NAME:-${RUN_PREFIX}-cv}"
MOLMO_SCORE_DETAILS_FILE="${MOLMO_SCORE_DETAILS_FILE:-${ROOT_DIR}/outputs/molmo2-smoke/molmo2-4b-pairwise-margin-full-b200-32fps-r1/score_details.json}"
TEMPORAL_FEATURE_DIR="${TEMPORAL_FEATURE_DIR:-${ROOT_DIR}/outputs/molmo-temporal-features/${FEATURE_RUN_NAME}}"

extract_job_id="$(
  sbatch --parsable \
    --partition="${EXTRACT_PARTITION:-hpg-b200}" \
    --gres="${EXTRACT_GRES:-gpu:b200:1}" \
    --time="${EXTRACT_TIME:-12:00:00}" \
    --export=ALL,MODEL_ID="${MODEL_ID}",MAX_FPS="${MAX_FPS}",ADAPTER_MAX_FRAMES="${ADAPTER_MAX_FRAMES}",RUN_NAME="${FEATURE_RUN_NAME}" \
    "${EXTRACT_SCRIPT}"
)"

adapter_job_id="$(
  sbatch --parsable \
    --dependency="afterok:${extract_job_id}" \
    --partition="${TRAIN_PARTITION:-hpg-turin}" \
    --time="${TRAIN_TIME:-04:00:00}" \
    --export=ALL,MOLMO_SCORE_DETAILS_FILE="${MOLMO_SCORE_DETAILS_FILE}",TEMPORAL_FEATURE_DIR="${TEMPORAL_FEATURE_DIR}",HIDDEN_DIM="${HIDDEN_DIM}",NUM_HEADS="${NUM_HEADS}",NUM_EPOCHS="${NUM_EPOCHS}",RUN_NAME="${ADAPTER_RUN_NAME}" \
    "${TRAIN_SCRIPT}"
)"

echo "Submitted Molmo temporal adapter chain"
echo "  extract_job_id: ${extract_job_id}"
echo "  adapter_job_id: ${adapter_job_id}"
echo "  feature_dir: ${TEMPORAL_FEATURE_DIR}"
echo "  score_details: ${MOLMO_SCORE_DETAILS_FILE}"
