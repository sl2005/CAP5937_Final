#!/usr/bin/env bash
# Override defaults at submission time, for example:
#   sbatch scripts/slurm/run_timeblind_fusion_head.sbatch
#   FEATURE_SET=molmo RUN_NAME=fusion-head-molmo sbatch scripts/slurm/run_timeblind_fusion_head.sbatch
#   NUM_EPOCHS=300 HIDDEN_DIM=64 RUN_NAME=fusion-head-fused-r2 sbatch scripts/slurm/run_timeblind_fusion_head.sbatch

#SBATCH --job-name=timeblind-fusion-head
#SBATCH --account=so589980.ucf
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.out
#SBATCH --error=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.err

set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
CONDA_BIN="/apps/conda/25.7.0/condabin/conda"
ENV_NAME="timeblind-challenge"

MOLMO_SCORE_DETAILS_FILE="${MOLMO_SCORE_DETAILS_FILE:-${ROOT_DIR}/outputs/molmo2-smoke/molmo2-8b-independent-full-b200-r1/score_details.json}"
VJEPA_SCORE_DETAILS_FILE="${VJEPA_SCORE_DETAILS_FILE:-${ROOT_DIR}/outputs/molmo2-smoke/molmo2-8b-vjepa2_1-vitG384-full-b200-r1/score_details.json}"
FEATURE_SET="${FEATURE_SET:-fused}"
MODEL_TYPE="${MODEL_TYPE:-symmetric_mlp}"
NUM_FOLDS="${NUM_FOLDS:-5}"
SEED="${SEED:-0}"
TOP_FAILURES_LIMIT="${TOP_FAILURES_LIMIT:-25}"
HIDDEN_DIM="${HIDDEN_DIM:-32}"
LEARNING_RATE="${LEARNING_RATE:-1e-3}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-4}"
BATCH_SIZE="${BATCH_SIZE:-128}"
NUM_EPOCHS="${NUM_EPOCHS:-200}"
RANKING_MARGIN="${RANKING_MARGIN:-0.5}"
CLASSIFICATION_WEIGHT="${CLASSIFICATION_WEIGHT:-1.0}"
RANKING_WEIGHT="${RANKING_WEIGHT:-0.5}"
SWAP_WEIGHT="${SWAP_WEIGHT:-0.25}"
RUN_NAME="${RUN_NAME:-fusion-head-${SLURM_JOB_ID}}"
RUN_DIR="${ROOT_DIR}/outputs/fusion-head/${RUN_NAME}"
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

echo "Running TimeBlind fusion head training"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  node: ${SLURMD_NODENAME:-unknown}"
echo "  molmo_score_details_file: ${MOLMO_SCORE_DETAILS_FILE}"
echo "  vjepa_score_details_file: ${VJEPA_SCORE_DETAILS_FILE}"
echo "  feature_set: ${FEATURE_SET}"
echo "  model_type: ${MODEL_TYPE}"
echo "  num_folds: ${NUM_FOLDS}"
echo "  seed: ${SEED}"
echo "  hidden_dim: ${HIDDEN_DIM}"
echo "  learning_rate: ${LEARNING_RATE}"
echo "  weight_decay: ${WEIGHT_DECAY}"
echo "  batch_size: ${BATCH_SIZE}"
echo "  num_epochs: ${NUM_EPOCHS}"
echo "  ranking_margin: ${RANKING_MARGIN}"
echo "  classification_weight: ${CLASSIFICATION_WEIGHT}"
echo "  ranking_weight: ${RANKING_WEIGHT}"
echo "  swap_weight: ${SWAP_WEIGHT}"
echo "  run_dir: ${RUN_DIR}"

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python - <<'PY'
import sklearn
import torch

print({"torch": torch.__version__, "cuda_available": torch.cuda.is_available()})
print({"sklearn": sklearn.__version__})
PY

fusion_args=(
  --molmo-score-details-file "${MOLMO_SCORE_DETAILS_FILE}"
  --feature-set "${FEATURE_SET}"
  --model-type "${MODEL_TYPE}"
  --num-folds "${NUM_FOLDS}"
  --seed "${SEED}"
  --top-failures-limit "${TOP_FAILURES_LIMIT}"
  --hidden-dim "${HIDDEN_DIM}"
  --learning-rate "${LEARNING_RATE}"
  --weight-decay "${WEIGHT_DECAY}"
  --batch-size "${BATCH_SIZE}"
  --num-epochs "${NUM_EPOCHS}"
  --ranking-margin "${RANKING_MARGIN}"
  --classification-weight "${CLASSIFICATION_WEIGHT}"
  --ranking-weight "${RANKING_WEIGHT}"
  --swap-weight "${SWAP_WEIGHT}"
  --output-dir "${RUN_DIR}"
  --output-json "${SUMMARY_FILE}"
)

if [[ -n "${VJEPA_SCORE_DETAILS_FILE}" ]]; then
  fusion_args+=(--vjepa-score-details-file "${VJEPA_SCORE_DETAILS_FILE}")
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/train_timeblind_fusion_head.py "${fusion_args[@]}"

echo "TimeBlind fusion head training finished"
echo "Summary: ${SUMMARY_FILE}"
echo "Predictions: ${RUN_DIR}/predictions.json"
echo "Score details: ${RUN_DIR}/score_details.json"
