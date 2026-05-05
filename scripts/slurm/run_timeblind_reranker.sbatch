#!/usr/bin/env bash
# Override defaults at submission time, for example:
#   sbatch scripts/slurm/run_timeblind_reranker.sbatch
#   FEATURE_SET=molmo RUN_NAME=reranker-molmo-only sbatch scripts/slurm/run_timeblind_reranker.sbatch
#   SPLIT_BY_ANSWER_TYPE=1 SPLIT_BY_SPECIAL_YESNO_BUCKETS=1 RUN_NAME=reranker-scoped sbatch scripts/slurm/run_timeblind_reranker.sbatch

#SBATCH --job-name=timeblind-reranker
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

BENCHMARK_ROOT="${BENCHMARK_ROOT:-${ROOT_DIR}/benchmark}"
DATASET_PATH="${DATASET_PATH:-${ROOT_DIR}/benchmark/TimeBlind/data.jsonl}"
MOLMO_SCORE_DETAILS_FILE="${MOLMO_SCORE_DETAILS_FILE:-${ROOT_DIR}/outputs/molmo2-smoke/molmo2-8b-independent-full-b200-r1/score_details.json}"
VJEPA_SCORE_DETAILS_FILE="${VJEPA_SCORE_DETAILS_FILE:-}"
FEATURE_SET="${FEATURE_SET:-all}"
MODEL_TYPE="${MODEL_TYPE:-logistic}"
CONTEXT_MODE="${CONTEXT_MODE:-delta_only}"
NUM_FOLDS="${NUM_FOLDS:-5}"
SEED="${SEED:-0}"
TOP_FAILURES_LIMIT="${TOP_FAILURES_LIMIT:-25}"
SPLIT_BY_ANSWER_TYPE="${SPLIT_BY_ANSWER_TYPE:-0}"
SPLIT_BY_SPECIAL_YESNO_BUCKETS="${SPLIT_BY_SPECIAL_YESNO_BUCKETS:-0}"
RUN_NAME="${RUN_NAME:-reranker-${SLURM_JOB_ID}}"
RUN_DIR="${ROOT_DIR}/outputs/reranker/${RUN_NAME}"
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

echo "Running TimeBlind reranker evaluation"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  node: ${SLURMD_NODENAME:-unknown}"
echo "  benchmark_root: ${BENCHMARK_ROOT}"
echo "  dataset_path: ${DATASET_PATH}"
echo "  molmo_score_details_file: ${MOLMO_SCORE_DETAILS_FILE}"
echo "  vjepa_score_details_file: ${VJEPA_SCORE_DETAILS_FILE:-none}"
echo "  feature_set: ${FEATURE_SET}"
echo "  model_type: ${MODEL_TYPE}"
echo "  context_mode: ${CONTEXT_MODE}"
echo "  num_folds: ${NUM_FOLDS}"
echo "  seed: ${SEED}"
echo "  split_by_answer_type: ${SPLIT_BY_ANSWER_TYPE}"
echo "  split_by_special_yesno_buckets: ${SPLIT_BY_SPECIAL_YESNO_BUCKETS}"
echo "  run_dir: ${RUN_DIR}"

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python - <<'PY'
import sklearn

print({"sklearn": sklearn.__version__})
PY

reranker_args=(
  --molmo-score-details-file "${MOLMO_SCORE_DETAILS_FILE}"
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --feature-set "${FEATURE_SET}"
  --model-type "${MODEL_TYPE}"
  --context-mode "${CONTEXT_MODE}"
  --num-folds "${NUM_FOLDS}"
  --seed "${SEED}"
  --top-failures-limit "${TOP_FAILURES_LIMIT}"
  --output-dir "${RUN_DIR}"
  --output-json "${SUMMARY_FILE}"
)

if [[ -n "${VJEPA_SCORE_DETAILS_FILE}" ]]; then
  reranker_args+=(--vjepa-score-details-file "${VJEPA_SCORE_DETAILS_FILE}")
fi

if [[ "${SPLIT_BY_ANSWER_TYPE}" == "1" ]]; then
  reranker_args+=(--split-by-answer-type)
fi

if [[ "${SPLIT_BY_SPECIAL_YESNO_BUCKETS}" == "1" ]]; then
  reranker_args+=(--split-by-special-yesno-buckets)
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/evaluate_timeblind_reranker.py "${reranker_args[@]}"

echo "TimeBlind reranker evaluation finished"
echo "Summary: ${SUMMARY_FILE}"
