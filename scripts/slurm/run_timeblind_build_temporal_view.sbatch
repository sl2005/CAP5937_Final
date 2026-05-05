#!/usr/bin/env bash
# Usage:
#   VIEW=reversed sbatch scripts/slurm/run_timeblind_build_temporal_view.sbatch
#   VIEW=first_half sbatch scripts/slurm/run_timeblind_build_temporal_view.sbatch
#   VIEW=last_half sbatch scripts/slurm/run_timeblind_build_temporal_view.sbatch
#   VIEW=speed2x sbatch scripts/slurm/run_timeblind_build_temporal_view.sbatch

#SBATCH --job-name=timeblind-build-view
#SBATCH --account=so589980.ucf
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --output=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.out
#SBATCH --error=/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge/outputs/slurm/%x-%j.err

set -euo pipefail

ROOT_DIR="/blue/so589980.ucf/li789192.ucf/projects/TimeBlindChallenge"
CONDA_BIN="/apps/conda/25.7.0/condabin/conda"
ENV_NAME="timeblind-challenge"

VIEW="${VIEW:?VIEW env var required (reversed|first_half|last_half|speed2x)}"
WORKERS="${WORKERS:-4}"

mkdir -p "${ROOT_DIR}/outputs/slurm"

unset PYTHONHOME || true
unset PYTHONPATH || true

cd "${ROOT_DIR}"

echo "Building temporal view videos"
echo "  job_id: ${SLURM_JOB_ID}"
echo "  view: ${VIEW}"
echo "  workers: ${WORKERS}"

"${CONDA_BIN}" run --no-capture-output -n "${ENV_NAME}" python scripts/build_temporal_views.py \
  --view "${VIEW}" \
  --workers "${WORKERS}"

echo "Temporal view build finished: ${VIEW}"
