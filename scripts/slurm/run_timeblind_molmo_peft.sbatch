#!/usr/bin/env bash
# Override defaults at submission time, for example:
#   METHOD=lora RUN_NAME=molmo2-4b-mc-lora-r1 sbatch scripts/slurm/run_timeblind_molmo_peft.sbatch
#   METHOD=dora NUM_EPOCHS=4 LEARNING_RATE=1e-4 sbatch scripts/slurm/run_timeblind_molmo_peft.sbatch

#SBATCH --job-name=timeblind-molmo-peft
#SBATCH --account=so589980.ucf
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.out
#SBATCH --error=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.err

set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
CONDA_BIN="/apps/conda/25.7.0/condabin/conda"
ENV_NAME="timeblind-challenge"

BENCHMARK_ROOT="${BENCHMARK_ROOT:-${ROOT_DIR}/benchmark}"
DATASET_PATH="${DATASET_PATH:-${ROOT_DIR}/benchmark/TimeBlind/data.jsonl}"
MODEL_ID="${MODEL_ID:-allenai/Molmo2-4B}"
METHOD="${METHOD:-lora}"
ANSWER_TYPE="${ANSWER_TYPE:-multiple_choice}"
TRAIN_TASK="${TRAIN_TASK:-answer}"
DEVICE_MAP="${DEVICE_MAP:-}"
PROMPT_STYLE="${PROMPT_STYLE:-default}"
MAX_FPS="${MAX_FPS:-32}"
NUM_EPOCHS="${NUM_EPOCHS:-3}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
SEED="${SEED:-0}"
TRAIN_LIMIT="${TRAIN_LIMIT:-}"
TARGET_MODULES="${TARGET_MODULES:-att_proj,attn_out}"
LORA_R="${LORA_R:-8}"
LORA_ALPHA="${LORA_ALPHA:-16}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"
LOG_EVERY="${LOG_EVERY:-50}"
HF_HOME="${HF_HOME:-${ROOT_DIR}/outputs/hf-cache}"
TORCH_HOME="${TORCH_HOME:-${ROOT_DIR}/outputs/torch-hub}"
RUN_NAME="${RUN_NAME:-molmo2-peft-${METHOD}-${SLURM_JOB_ID}}"
RUN_DIR="${ROOT_DIR}/outputs/molmo-peft/${RUN_NAME}"

mkdir -p "${ROOT_DIR}/outputs/slurm" "${RUN_DIR}" "${HF_HOME}" "${TORCH_HOME}"

unset PYTHONHOME || true
unset PYTHONPATH || true

export HF_HOME
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export TORCH_HOME
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "${ROOT_DIR}"

echo "Running TimeBlind Molmo PEFT training"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  method: ${METHOD}"
echo "  model_id: ${MODEL_ID}"
echo "  answer_type: ${ANSWER_TYPE}"
echo "  train_task: ${TRAIN_TASK}"
echo "  device_map: ${DEVICE_MAP:-none}"
echo "  prompt_style: ${PROMPT_STYLE}"
echo "  max_fps: ${MAX_FPS}"
echo "  num_epochs: ${NUM_EPOCHS}"
echo "  learning_rate: ${LEARNING_RATE}"
echo "  gradient_accumulation_steps: ${GRADIENT_ACCUMULATION_STEPS}"
echo "  target_modules: ${TARGET_MODULES}"
echo "  run_dir: ${RUN_DIR}"

nvidia-smi

train_args=(
  --model-id "${MODEL_ID}"
  --benchmark-root "${BENCHMARK_ROOT}"
  --dataset-path "${DATASET_PATH}"
  --output-dir "${RUN_DIR}"
  --hf-home "${HF_HOME}"
  --torch-home "${TORCH_HOME}"
  --prompt-style "${PROMPT_STYLE}"
  --answer-type "${ANSWER_TYPE}"
  --train-task "${TRAIN_TASK}"
  --method "${METHOD}"
  --max-fps "${MAX_FPS}"
  --num-epochs "${NUM_EPOCHS}"
  --learning-rate "${LEARNING_RATE}"
  --weight-decay "${WEIGHT_DECAY}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS}"
  --max-grad-norm "${MAX_GRAD_NORM}"
  --warmup-ratio "${WARMUP_RATIO}"
  --seed "${SEED}"
  --target-modules "${TARGET_MODULES}"
  --lora-r "${LORA_R}"
  --lora-alpha "${LORA_ALPHA}"
  --lora-dropout "${LORA_DROPOUT}"
  --log-every "${LOG_EVERY}"
)

if [[ -n "${DEVICE_MAP}" ]]; then
  train_args+=(--device-map "${DEVICE_MAP}")
fi

if [[ -n "${TRAIN_LIMIT}" ]]; then
  train_args+=(--train-limit "${TRAIN_LIMIT}")
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/train_timeblind_molmo_peft.py "${train_args[@]}"

echo "TimeBlind Molmo PEFT training finished"
echo "Summary: ${RUN_DIR}/summary.json"
echo "Model dir: ${RUN_DIR}/model"
