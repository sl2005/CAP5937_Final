#!/usr/bin/env bash
# Override defaults at submission time, for example:
#   sbatch scripts/slurm/run_timeblind_temporal_adapter.sbatch
#   MOLMO_SCORE_DETAILS_FILE=/path/to/score_details.json TEMPORAL_FEATURE_DIR=/path/to/features RUN_NAME=temporal-adapter-4b32 sbatch scripts/slurm/run_timeblind_temporal_adapter.sbatch

#SBATCH --job-name=timeblind-temporal-adapter
#SBATCH --account=so589980.ucf
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.out
#SBATCH --error=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.err

set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
CONDA_BIN="/apps/conda/25.7.0/condabin/conda"
ENV_NAME="timeblind-challenge"

BENCHMARK_ROOT="${BENCHMARK_ROOT:-${ROOT_DIR}/benchmark}"
DATASET_PATH="${DATASET_PATH:-${ROOT_DIR}/benchmark/TimeBlind/data.jsonl}"
MOLMO_SCORE_DETAILS_FILE="${MOLMO_SCORE_DETAILS_FILE:-${ROOT_DIR}/outputs/molmo2-smoke/molmo2-4b-pairwise-margin-full-b200-32fps-r1/score_details.json}"
TEMPORAL_FEATURE_DIR="${TEMPORAL_FEATURE_DIR:-${ROOT_DIR}/outputs/molmo-temporal-features/molmo2-4b-32fps-r1}"
MODEL_TYPE="${MODEL_TYPE:-question_conditioned_attention}"
NUM_FOLDS="${NUM_FOLDS:-5}"
SEED="${SEED:-0}"
TOP_FAILURES_LIMIT="${TOP_FAILURES_LIMIT:-25}"
HIDDEN_DIM="${HIDDEN_DIM:-128}"
NUM_HEADS="${NUM_HEADS:-4}"
DROPOUT="${DROPOUT:-0.1}"
LEARNING_RATE="${LEARNING_RATE:-5e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
BATCH_SIZE="${BATCH_SIZE:-32}"
NUM_EPOCHS="${NUM_EPOCHS:-80}"
RANKING_MARGIN="${RANKING_MARGIN:-0.5}"
CLASSIFICATION_WEIGHT="${CLASSIFICATION_WEIGHT:-1.0}"
RANKING_WEIGHT="${RANKING_WEIGHT:-0.5}"
RUN_NAME="${RUN_NAME:-temporal-adapter-${SLURM_JOB_ID}}"
RUN_DIR="${ROOT_DIR}/outputs/temporal-adapter/${RUN_NAME}"
SUMMARY_FILE="${RUN_DIR}/summary.json"

mkdir -p "${ROOT_DIR}/outputs/slurm" "${RUN_DIR}"

unset PYTHONHOME || true
unset PYTHONPATH || true

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=""

cd "${ROOT_DIR}"

echo "Running TimeBlind temporal adapter training"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  molmo_score_details_file: ${MOLMO_SCORE_DETAILS_FILE}"
echo "  temporal_feature_dir: ${TEMPORAL_FEATURE_DIR}"
echo "  model_type: ${MODEL_TYPE}"
echo "  hidden_dim: ${HIDDEN_DIM}"
echo "  num_heads: ${NUM_HEADS}"
echo "  dropout: ${DROPOUT}"
echo "  learning_rate: ${LEARNING_RATE}"
echo "  weight_decay: ${WEIGHT_DECAY}"
echo "  batch_size: ${BATCH_SIZE}"
echo "  num_epochs: ${NUM_EPOCHS}"
echo "  run_dir: ${RUN_DIR}"

train_args=(
  --molmo-score-details-file "${MOLMO_SCORE_DETAILS_FILE}"
  --temporal-feature-dir "${TEMPORAL_FEATURE_DIR}"
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --model-type "${MODEL_TYPE}"
  --num-folds "${NUM_FOLDS}"
  --seed "${SEED}"
  --top-failures-limit "${TOP_FAILURES_LIMIT}"
  --hidden-dim "${HIDDEN_DIM}"
  --num-heads "${NUM_HEADS}"
  --dropout "${DROPOUT}"
  --learning-rate "${LEARNING_RATE}"
  --weight-decay "${WEIGHT_DECAY}"
  --batch-size "${BATCH_SIZE}"
  --num-epochs "${NUM_EPOCHS}"
  --ranking-margin "${RANKING_MARGIN}"
  --classification-weight "${CLASSIFICATION_WEIGHT}"
  --ranking-weight "${RANKING_WEIGHT}"
  --output-dir "${RUN_DIR}"
  --output-json "${SUMMARY_FILE}"
)

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/train_timeblind_temporal_adapter.py "${train_args[@]}"

echo "TimeBlind temporal adapter training finished"
echo "Summary: ${SUMMARY_FILE}"
echo "Predictions: ${RUN_DIR}/predictions.json"
echo "Score details: ${RUN_DIR}/score_details.json"
