#!/usr/bin/env bash
# Override defaults at submission time, for example:
#   sbatch scripts/slurm/run_timeblind_temporal_adapter_extract.sbatch
#   RUN_NAME=molmo-temporal-4b-32fps MODEL_ID=allenai/Molmo2-4B MAX_FPS=32 sbatch --partition=hpg-b200 --gres=gpu:b200:1 scripts/slurm/run_timeblind_temporal_adapter_extract.sbatch

#SBATCH --job-name=timeblind-temporal-extract
#SBATCH --account=so589980.ucf
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.out
#SBATCH --error=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.err

set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
CONDA_BIN="/apps/conda/25.7.0/condabin/conda"
ENV_NAME="timeblind-challenge"

BENCHMARK_ROOT="${BENCHMARK_ROOT:-${ROOT_DIR}/benchmark}"
DATASET_PATH="${DATASET_PATH:-${ROOT_DIR}/benchmark/TimeBlind/data.jsonl}"
MODEL_ID="${MODEL_ID:-allenai/Molmo2-4B}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
MAX_FPS="${MAX_FPS:-32}"
ADAPTER_MAX_FRAMES="${ADAPTER_MAX_FRAMES:-96}"
LIMIT_INSTANCES="${LIMIT_INSTANCES:-}"
PROGRESS_EVERY="${PROGRESS_EVERY:-25}"
HF_HOME="${HF_HOME:-${ROOT_DIR}/outputs/hf-cache}"
TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/outputs/torch-hub}"
RUN_NAME="${RUN_NAME:-molmo-temporal-features-${SLURM_JOB_ID}}"
OUTPUT_DIR="${ROOT_DIR}/outputs/molmo-temporal-features/${RUN_NAME}"

mkdir -p "${ROOT_DIR}/outputs/slurm" "${OUTPUT_DIR}" "${HF_HOME}" "${TORCH_HOME}"

unset PYTHONHOME || true
unset PYTHONPATH || true

export HF_HOME
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "${ROOT_DIR}"

echo "Running TimeBlind Molmo temporal feature extraction"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  model_id: ${MODEL_ID}"
echo "  max_fps: ${MAX_FPS}"
echo "  adapter_max_frames: ${ADAPTER_MAX_FRAMES}"
echo "  limit_instances: ${LIMIT_INSTANCES:-all}"
echo "  output_dir: ${OUTPUT_DIR}"

nvidia-smi

extract_args=(
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --output-dir "${OUTPUT_DIR}"
  --model-id "${MODEL_ID}"
  --device-map "${DEVICE_MAP}"
  --max-fps "${MAX_FPS}"
  --adapter-max-frames "${ADAPTER_MAX_FRAMES}"
  --hf-home "${HF_HOME}"
  --torch-home "${TORCH_HOME}"
  --progress-every "${PROGRESS_EVERY}"
)

if [[ -n "${LIMIT_INSTANCES}" ]]; then
  extract_args+=(--limit-instances "${LIMIT_INSTANCES}")
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/extract_timeblind_molmo_temporal_features.py "${extract_args[@]}"

echo "TimeBlind Molmo temporal feature extraction finished"
echo "Output dir: ${OUTPUT_DIR}"
