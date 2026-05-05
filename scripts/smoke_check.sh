#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="timeblind-challenge"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCHMARK_DIR="${ROOT_DIR}/benchmark"
DATA_PATH="${BENCHMARK_DIR}/TimeBlind/data.jsonl"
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

if ! "${CONDA_BIN}" env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "Conda environment ${ENV_NAME} does not exist. Run ./scripts/setup_timeblind.sh first." >&2
  exit 1
fi

if [[ ! -f "${DATA_PATH}" ]]; then
  echo "Dataset file not found: ${DATA_PATH}" >&2
  exit 1
fi

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python - <<PY
import json
from pathlib import Path

benchmark_dir = Path(r"${BENCHMARK_DIR}")
data_path = Path(r"${DATA_PATH}")

count = 0
first_sample = None
with data_path.open("r", encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if not line:
            continue
        sample = json.loads(line)
        count += 1
        if first_sample is None:
            first_sample = sample

if count == 0 or first_sample is None:
    raise SystemExit("Dataset is empty")

video_path = benchmark_dir / first_sample["video_path"]
if not video_path.is_file():
    raise SystemExit(f"Sample video is missing: {video_path}")

print(f"Loaded {count} samples from {data_path}")
print(f"Verified sample video: {video_path}")
PY

echo "Running upstream evaluation smoke test"
(
  cd "${BENCHMARK_DIR}"
  "${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python evaluate.py
)

echo "Smoke check completed successfully"
