#!/usr/bin/env bash
# Polarity-contrastive scorer run for the Molmo2-4B baseline.
# Override defaults at submission time, for example:
#   RUN_NAME=polarity-contrastive-4b-32fps sbatch scripts/slurm/run_timeblind_polarity_contrastive.sbatch
#   MAX_FPS=32 MODEL_ID=allenai/Molmo2-4B sbatch scripts/slurm/run_timeblind_polarity_contrastive.sbatch

#SBATCH --job-name=timeblind-polarity-contrastive
#SBATCH --account=so589980.ucf
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.out
#SBATCH --error=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.err

set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
CONDA_BIN="/apps/conda/25.7.0/condabin/conda"
ENV_NAME="timeblind-challenge"

BENCHMARK_ROOT="${BENCHMARK_ROOT:-${ROOT_DIR}/benchmark}"
DATASET_PATH="${DATASET_PATH:-${ROOT_DIR}/benchmark/TimeBlind/data.jsonl}"
MODEL_ID="${MODEL_ID:-allenai/Molmo2-4B}"
LIMIT_INSTANCES="${LIMIT_INSTANCES:-}"
MAX_FPS="${MAX_FPS:-32}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DECISION_POLICY="${DECISION_POLICY:-pairwise-margin}"
PROMPT_STYLE="${PROMPT_STYLE:-default}"
PROGRESS_EVERY="${PROGRESS_EVERY:-50}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-200}"
HF_HOME="${HF_HOME:-${ROOT_DIR}/outputs/hf-cache}"
TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/outputs/torch-hub}"
RUN_NAME="${RUN_NAME:-polarity-contrastive-${SLURM_JOB_ID}}"
RUN_DIR="${ROOT_DIR}/outputs/molmo2-smoke/${RUN_NAME}"
PREDICTIONS_FILE="${RUN_DIR}/predictions.json"
SCORE_DETAILS_FILE="${RUN_DIR}/score_details.json"
DIAGNOSTICS_FILE="${RUN_DIR}/diagnostics.json"

mkdir -p "${ROOT_DIR}/outputs/slurm" "${RUN_DIR}" "${HF_HOME}" "${TORCH_HOME}"

unset PYTHONHOME || true
unset PYTHONPATH || true

export HF_HOME
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "${ROOT_DIR}"

echo "Running TimeBlind polarity-contrastive scorer"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  node: ${SLURMD_NODENAME:-unknown}"
echo "  model_id: ${MODEL_ID}"
echo "  max_fps: ${MAX_FPS}"
echo "  decision_policy: ${DECISION_POLICY}"
echo "  prompt_style: ${PROMPT_STYLE}"
echo "  run_dir: ${RUN_DIR}"

nvidia-smi

baseline_args=(
  --backend molmo2_polarity_contrastive
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --model-id "${MODEL_ID}"
  --device-map "${DEVICE_MAP}"
  --max-fps "${MAX_FPS}"
  --prompt-style "${PROMPT_STYLE}"
  --hf-home "${HF_HOME}"
  --torch-home "${TORCH_HOME}"
  --decision-policy "${DECISION_POLICY}"
  --progress-every "${PROGRESS_EVERY}"
  --checkpoint-every "${CHECKPOINT_EVERY}"
  --output-file "${PREDICTIONS_FILE}"
  --score-details-file "${SCORE_DETAILS_FILE}"
)

if [[ -n "${LIMIT_INSTANCES}" ]]; then
  baseline_args+=(--limit-instances "${LIMIT_INSTANCES}")
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/run_timeblind_baseline.py "${baseline_args[@]}"

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python "${ROOT_DIR}/benchmark/utils.py" \
  --results_dir "${PREDICTIONS_FILE}" \
  --dataset_path "${DATASET_PATH}"

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/analyze_timeblind_results.py \
  --score-details-file "${SCORE_DETAILS_FILE}" \
  --benchmark-root "${BENCHMARK_ROOT}" \
  --dataset-path "${DATASET_PATH}" \
  --decision-policy "${DECISION_POLICY}" \
  --output-json "${DIAGNOSTICS_FILE}"

echo "Polarity-contrastive run finished"
echo "Predictions: ${PREDICTIONS_FILE}"
echo "Score details: ${SCORE_DETAILS_FILE}"
echo "Diagnostics: ${DIAGNOSTICS_FILE}"
