#!/usr/bin/env bash
# Override defaults at submission time, for example:
#   LIMIT_INSTANCES=4 sbatch scripts/slurm/run_molmo2_smoke.sbatch
#   RUN_NAME=molmo2-vjepa2-full BACKEND=molmo2_vjepa2 MODEL_ID=allenai/Molmo2-8B sbatch --partition=hpg-b200 --gres=gpu:b200:1 --time=08:00:00 scripts/slurm/run_molmo2_smoke.sbatch
#   BACKEND=molmo2 MODEL_ID=allenai/Molmo2-8B sbatch --partition=hpg-b200 --gres=gpu:b200:1 scripts/slurm/run_molmo2_smoke.sbatch
#   BACKEND=molmo2 MODEL_ID=allenai/Molmo2-8B DECISION_POLICY=pairwise-margin sbatch --partition=hpg-b200 --gres=gpu:b200:1 scripts/slurm/run_molmo2_smoke.sbatch

#SBATCH --job-name=timeblind-molmo2-smoke
#SBATCH --account=so589980.ucf
#SBATCH --partition=hpg-turin
#SBATCH --gres=gpu:l4:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.out
#SBATCH --error=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.err

set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
CONDA_BIN="/apps/conda/25.7.0/condabin/conda"
ENV_NAME="timeblind-challenge"

BENCHMARK_ROOT="${BENCHMARK_ROOT:-${ROOT_DIR}/benchmark}"
DATASET_PATH="${DATASET_PATH:-${ROOT_DIR}/benchmark/TimeBlind/data.jsonl}"
BACKEND="${BACKEND:-molmo2_vjepa2}"
MODEL_ID="${MODEL_ID:-allenai/Molmo2-8B}"
VJEPA_MODEL_ID="${VJEPA_MODEL_ID:-torchhub:vjepa2_1_vit_gigantic_384}"
VJEPA_FRAMES_PER_CLIP="${VJEPA_FRAMES_PER_CLIP:-64}"
MOLMO_WEIGHT="${MOLMO_WEIGHT:-1.0}"
VJEPA_WEIGHT="${VJEPA_WEIGHT:-0.35}"
LIMIT_INSTANCES="${LIMIT_INSTANCES:-}"
MAX_FPS="${MAX_FPS:-1.0}"
DEVICE_MAP="${DEVICE_MAP:-auto}"
DECISION_POLICY="${DECISION_POLICY:-independent}"
PROMPT_STYLE="${PROMPT_STYLE:-default}"
ALLOW_PUBLIC_TEMPLATE_POLICY="${ALLOW_PUBLIC_TEMPLATE_POLICY:-0}"
PROGRESS_EVERY="${PROGRESS_EVERY:-50}"
CHECKPOINT_EVERY="${CHECKPOINT_EVERY:-200}"
HF_HOME="${HF_HOME:-${ROOT_DIR}/outputs/hf-cache}"
TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/outputs/torch-hub}"
RUN_NAME="${RUN_NAME:-molmo2-smoke-${SLURM_JOB_ID}}"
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

echo "Running TimeBlind model test"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  node: ${SLURMD_NODENAME:-unknown}"
echo "  backend: ${BACKEND}"
echo "  benchmark_root: ${BENCHMARK_ROOT}"
echo "  dataset_path: ${DATASET_PATH}"
echo "  model_id: ${MODEL_ID}"
echo "  vjepa_model_id: ${VJEPA_MODEL_ID}"
echo "  vjepa_frames_per_clip: ${VJEPA_FRAMES_PER_CLIP}"
echo "  molmo_weight: ${MOLMO_WEIGHT}"
echo "  vjepa_weight: ${VJEPA_WEIGHT}"
echo "  limit_instances: ${LIMIT_INSTANCES:-all}"
echo "  max_fps: ${MAX_FPS}"
echo "  decision_policy: ${DECISION_POLICY}"
echo "  prompt_style: ${PROMPT_STYLE}"
echo "  allow_public_template_policy: ${ALLOW_PUBLIC_TEMPLATE_POLICY}"
echo "  progress_every: ${PROGRESS_EVERY}"
echo "  checkpoint_every: ${CHECKPOINT_EVERY}"
echo "  hf_home: ${HF_HOME}"
echo "  torch_home: ${TORCH_HOME}"
echo "  run_dir: ${RUN_DIR}"

nvidia-smi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python - <<'PY'
import torch

info = {
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "device_count": torch.cuda.device_count(),
}
print(info)
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available inside the Slurm job environment.")
print({"device_name": torch.cuda.get_device_name(0)})
PY

baseline_args=(
  --backend "${BACKEND}"
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --model-id "${MODEL_ID}"
  --vjepa-model-id "${VJEPA_MODEL_ID}"
  --vjepa-frames-per-clip "${VJEPA_FRAMES_PER_CLIP}"
  --molmo-weight "${MOLMO_WEIGHT}"
  --vjepa-weight "${VJEPA_WEIGHT}"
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

if [[ "${ALLOW_PUBLIC_TEMPLATE_POLICY}" == "1" ]]; then
  baseline_args+=(--allow-public-template-policy)
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/run_timeblind_baseline.py "${baseline_args[@]}"

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python "${ROOT_DIR}/benchmark/utils.py" \
  --results_dir "${PREDICTIONS_FILE}" \
  --dataset_path "${DATASET_PATH}"

analysis_args=(
  --score-details-file "${SCORE_DETAILS_FILE}"
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --decision-policy "${DECISION_POLICY}"
  --output-json "${DIAGNOSTICS_FILE}"
)

if [[ "${ALLOW_PUBLIC_TEMPLATE_POLICY}" == "1" ]]; then
  analysis_args+=(--allow-public-template-policy)
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/analyze_timeblind_results.py "${analysis_args[@]}"

echo "Molmo2 smoke test finished"
echo "Predictions: ${PREDICTIONS_FILE}"
echo "Score details: ${SCORE_DETAILS_FILE}"
echo "Score file: ${RUN_DIR}/score_predictions.json"
echo "Diagnostics: ${DIAGNOSTICS_FILE}"
