#!/usr/bin/env bash
# Build a hybrid artifact that takes yes/no from one score_details source and
# multiple-choice from another.

#SBATCH --job-name=timeblind-answer-hybrid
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
YES_NO_SCORE_DETAILS_FILE="${YES_NO_SCORE_DETAILS_FILE:?YES_NO_SCORE_DETAILS_FILE required}"
MULTIPLE_CHOICE_SCORE_DETAILS_FILE="${MULTIPLE_CHOICE_SCORE_DETAILS_FILE:?MULTIPLE_CHOICE_SCORE_DETAILS_FILE required}"
OUT_DIR="${OUT_DIR:?OUT_DIR required}"
DECISION_POLICY="${DECISION_POLICY:-pairwise-margin}"

mkdir -p "${ROOT_DIR}/outputs/slurm" "${OUT_DIR}"

unset PYTHONHOME || true
unset PYTHONPATH || true

cd "${ROOT_DIR}"

echo "Running TimeBlind answer-type hybrid build"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  yes_no_score_details_file: ${YES_NO_SCORE_DETAILS_FILE}"
echo "  multiple_choice_score_details_file: ${MULTIPLE_CHOICE_SCORE_DETAILS_FILE}"
echo "  out_dir: ${OUT_DIR}"

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/build_answer_type_hybrid.py \
  --yes-no-score-details "${YES_NO_SCORE_DETAILS_FILE}" \
  --multiple-choice-score-details "${MULTIPLE_CHOICE_SCORE_DETAILS_FILE}" \
  --out-dir "${OUT_DIR}" \
  --benchmark-root "${BENCHMARK_ROOT}" \
  --dataset-path "${DATASET_PATH}" \
  --decision-policy "${DECISION_POLICY}"

echo "TimeBlind answer-type hybrid build finished"
echo "Output dir: ${OUT_DIR}"
