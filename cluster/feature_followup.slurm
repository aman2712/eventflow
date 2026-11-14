#!/usr/bin/env bash
# Stage 3 feature follow-up (tuning, re-selection, fold-fitted groups, trims, calibration).
# CPU-bound gradient boosting: asks for many cores and no GPU.
# Submit from the repo root:  sbatch cluster/feature_followup.slurm   (or: make hpc-followup)
#SBATCH --job-name=followup
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=24
#SBATCH --mem=40G
#SBATCH --time=23:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
VENV_DIR="${VENV_DIR:-$HOME/venvs/eventflow}"
cd "${SLURM_SUBMIT_DIR:-.}"
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1

echo "Job: $SLURM_JOB_ID  Node: $(hostname)  CPUs: ${SLURM_CPUS_PER_TASK:-?}  Started: $(date)"
python -m eventflow.feature_followup
echo "Finished: $(date)"
