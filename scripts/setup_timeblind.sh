#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="timeblind-challenge"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_FILE="${ROOT_DIR}/environment.yml"
BENCHMARK_DIR="${ROOT_DIR}/benchmark"
DATASET_DIR="${BENCHMARK_DIR}/TimeBlind"
CODE_URL="https://github.com/Baiqi-Li/TimeBlind.git"
DATA_URL="https://huggingface.co/datasets/BaiqiL/TimeBlind"
CONDA_BIN="${CONDA_EXE:-}"

# The cluster shell exports PYTHONHOME, which breaks conda's Python bootstrap.
unset PYTHONHOME || true
unset PYTHONPATH || true

if [[ -z "${CONDA_BIN}" ]]; then
  if command -v conda >/dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
  elif [[ -x /apps/conda/25.7.0/condabin/conda ]]; then
    CONDA_BIN="/apps/conda/25.7.0/condabin/conda"
  else
    echo "conda is not available on PATH and no fallback binary was found" >&2
    exit 1
  fi
fi

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing environment file: ${ENV_FILE}" >&2
  exit 1
fi

mkdir -p "${ROOT_DIR}/experiments" "${ROOT_DIR}/outputs"

if "${CONDA_BIN}" env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Updating Conda environment: ${ENV_NAME}"
  "${CONDA_BIN}" env update -f "${ENV_FILE}" --prune
else
  echo "Creating Conda environment: ${ENV_NAME}"
  "${CONDA_BIN}" env create -f "${ENV_FILE}"
fi

echo "Installing Git LFS hooks for the active user"
"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" git lfs install --skip-repo

if [[ -e "${BENCHMARK_DIR}" && ! -d "${BENCHMARK_DIR}/.git" ]]; then
  echo "Refusing to use existing path without a git checkout: ${BENCHMARK_DIR}" >&2
  exit 1
fi

if [[ ! -d "${BENCHMARK_DIR}/.git" ]]; then
  echo "Cloning benchmark code into ${BENCHMARK_DIR}"
  "${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" git clone "${CODE_URL}" "${BENCHMARK_DIR}"
else
  echo "Benchmark repo already present at ${BENCHMARK_DIR}"
fi

if [[ -e "${DATASET_DIR}" && ! -d "${DATASET_DIR}/.git" ]]; then
  echo "Refusing to use existing path without a git checkout: ${DATASET_DIR}" >&2
  exit 1
fi

if [[ ! -d "${DATASET_DIR}/.git" ]]; then
  echo "Cloning dataset into ${DATASET_DIR}"
  "${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" git clone "${DATA_URL}" "${DATASET_DIR}"
else
  echo "Dataset repo already present at ${DATASET_DIR}"
  echo "Ensuring Git LFS video files are present"
  "${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" git -C "${DATASET_DIR}" lfs pull
fi

cat <<EOF
Setup complete.

Activate the environment:
  conda activate ${ENV_NAME}

Run the smoke check:
  ./scripts/smoke_check.sh
EOF
