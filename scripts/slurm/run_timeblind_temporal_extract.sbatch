#!/usr/bin/env bash
# Override defaults at submission time, for example:
#   sbatch scripts/slurm/run_timeblind_temporal_extract.sbatch
#   LIMIT_INSTANCES=4 RUN_NAME=vjepa-temporal-smoke sbatch scripts/slurm/run_timeblind_temporal_extract.sbatch
#   RUN_NAME=vjepa-temporal-full-r1 VJEPA_FRAMES_PER_CLIP=64 sbatch --partition=hpg-b200 --gres=gpu:b200:1 --time=12:00:00 scripts/slurm/run_timeblind_temporal_extract.sbatch

#SBATCH --job-name=timeblind-vjepa-temporal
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
VJEPA_MODEL_ID="${VJEPA_MODEL_ID:-torchhub:vjepa2_1_vit_gigantic_384}"
VJEPA_FRAMES_PER_CLIP="${VJEPA_FRAMES_PER_CLIP:-64}"
DEVICE="${DEVICE:-auto}"
LIMIT_INSTANCES="${LIMIT_INSTANCES:-}"
PROGRESS_EVERY="${PROGRESS_EVERY:-50}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-200}"
HF_HOME="${HF_HOME:-${ROOT_DIR}/outputs/hf-cache}"
TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/outputs/torch-hub}"
RUN_NAME="${RUN_NAME:-vjepa-temporal-${SLURM_JOB_ID}}"
RUN_DIR="${ROOT_DIR}/outputs/temporal/${RUN_NAME}"
OUTPUT_FILE="${RUN_DIR}/score_details.json"

mkdir -p "${ROOT_DIR}/outputs/slurm" "${RUN_DIR}" "${HF_HOME}" "${TORCH_HOME}"

unset PYTHONHOME || true
unset PYTHONPATH || true

export HF_HOME
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "${ROOT_DIR}"

check_args=(
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --output-file "${OUTPUT_FILE}"
)
if [[ -n "${LIMIT_INSTANCES}" ]]; then
  check_args+=(--limit-instances "${LIMIT_INSTANCES}")
fi

if "${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/check_timeblind_temporal_artifact.py "${check_args[@]}"; then
  echo "Temporal artifact already complete: ${OUTPUT_FILE}"
  exit 0
fi

echo "Running TimeBlind temporal feature extraction"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  node: ${SLURMD_NODENAME:-unknown}"
echo "  benchmark_root: ${BENCHMARK_ROOT}"
echo "  dataset_path: ${DATASET_PATH}"
echo "  vjepa_model_id: ${VJEPA_MODEL_ID}"
echo "  vjepa_frames_per_clip: ${VJEPA_FRAMES_PER_CLIP}"
echo "  device: ${DEVICE}"
echo "  limit_instances: ${LIMIT_INSTANCES:-all}"
echo "  progress_every: ${PROGRESS_EVERY}"
echo "  checkpoint_every: ${CHECKPOINT_EVERY}"
echo "  hf_home: ${HF_HOME}"
echo "  torch_home: ${TORCH_HOME}"
echo "  run_dir: ${RUN_DIR}"

nvidia-smi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python - <<'PY'
import torch

print({
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "device_count": torch.cuda.device_count(),
})
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside the Slurm job environment.")
print({"device_name": torch.cuda.get_device_name(0)})
PY

extract_args=(
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --output-file "${OUTPUT_FILE}"
  --vjepa-model-id "${VJEPA_MODEL_ID}"
  --vjepa-frames-per-clip "${VJEPA_FRAMES_PER_CLIP}"
  --device "${DEVICE}"
  --progress-every "${PROGRESS_EVERY}"
  --checkpoint-every "${CHECKPOINT_EVERY}"
  --hf-home "${HF_HOME}"
  --torch-home "${TORCH_HOME}"
)

if [[ -n "${LIMIT_INSTANCES}" ]]; then
  extract_args+=(--limit-instances "${LIMIT_INSTANCES}")
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/extract_timeblind_temporal_features.py "${extract_args[@]}"

echo "TimeBlind temporal extraction finished"
echo "Temporal artifact: ${OUTPUT_FILE}"
