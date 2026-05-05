#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
SBATCH_BIN="/opt/slurm/bin/sbatch"
BASELINE_SCRIPT="${ROOT_DIR}/scripts/slurm/run_molmo2_smoke.sbatch"
RERANKER_SCRIPT="${ROOT_DIR}/scripts/slurm/run_timeblind_reranker.sbatch"

MODEL_ID="${MODEL_ID:-allenai/Molmo2-4B}"
MAX_FPS="${MAX_FPS:-32}"
DECISION_POLICY="${DECISION_POLICY:-pairwise-margin}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
BASELINE_PARTITION="${BASELINE_PARTITION:-hpg-b200}"
BASELINE_GRES="${BASELINE_GRES:-gpu:b200:1}"
BASELINE_TIME="${BASELINE_TIME:-24:00:00}"
BASELINE_MEM="${BASELINE_MEM:-128G}"
BASELINE_CPUS="${BASELINE_CPUS:-8}"
RERANKER_PARTITION="${RERANKER_PARTITION:-hpg-turin}"
RERANKER_TIME="${RERANKER_TIME:-02:00:00}"
RERANKER_MEM="${RERANKER_MEM:-32G}"
RERANKER_CPUS="${RERANKER_CPUS:-8}"
RUN_PREFIX="${RUN_PREFIX:-molmo2-4b-32fps-prompt-matrix}"

run1_name="${RUN_PREFIX}-default-pairwise-margin"
run2_name="${RUN_PREFIX}-temporal-pairwise-margin"
run3_name="${RUN_PREFIX}-temporal-reranker"

run2_score_details="${ROOT_DIR}/outputs/molmo2-smoke/${run2_name}/score_details.json"

job1="$(
  env \
    BACKEND="molmo2" \
    MODEL_ID="${MODEL_ID}" \
    MAX_FPS="${MAX_FPS}" \
    DECISION_POLICY="${DECISION_POLICY}" \
    DEVICE_MAP="${DEVICE_MAP}" \
    PROMPT_STYLE="default" \
    RUN_NAME="${run1_name}" \
    "${SBATCH_BIN}" \
      --partition="${BASELINE_PARTITION}" \
      --gres="${BASELINE_GRES}" \
      --time="${BASELINE_TIME}" \
      --mem="${BASELINE_MEM}" \
      --cpus-per-task="${BASELINE_CPUS}" \
      --parsable \
      "${BASELINE_SCRIPT}"
)"

job2="$(
  env \
    BACKEND="molmo2" \
    MODEL_ID="${MODEL_ID}" \
    MAX_FPS="${MAX_FPS}" \
    DECISION_POLICY="${DECISION_POLICY}" \
    DEVICE_MAP="${DEVICE_MAP}" \
    PROMPT_STYLE="temporal-guidance" \
    RUN_NAME="${run2_name}" \
    "${SBATCH_BIN}" \
      --partition="${BASELINE_PARTITION}" \
      --gres="${BASELINE_GRES}" \
      --time="${BASELINE_TIME}" \
      --mem="${BASELINE_MEM}" \
      --cpus-per-task="${BASELINE_CPUS}" \
      --parsable \
      "${BASELINE_SCRIPT}"
)"

job3="$(
  env \
    MOLMO_SCORE_DETAILS_FILE="${run2_score_details}" \
    FEATURE_SET="molmo" \
    MODEL_TYPE="logistic" \
    CONTEXT_MODE="delta_only" \
    RUN_NAME="${run3_name}" \
    "${SBATCH_BIN}" \
      --dependency="afterok:${job2}" \
      --partition="${RERANKER_PARTITION}" \
      --time="${RERANKER_TIME}" \
      --mem="${RERANKER_MEM}" \
      --cpus-per-task="${RERANKER_CPUS}" \
      --parsable \
      "${RERANKER_SCRIPT}"
)"

echo "Submitted TimeBlind prompt/reranker matrix"
echo "  job1_default_pairwise_margin: ${job1}"
echo "  job2_temporal_guidance_pairwise_margin: ${job2}"
echo "  job3_temporal_guidance_swap_safe_reranker: ${job3}"
echo "  job2_score_details: ${run2_score_details}"
