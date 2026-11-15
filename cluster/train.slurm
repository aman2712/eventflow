#!/usr/bin/env bash
# Train one experiment on a GPU node.
# Submit from the repo root:  sbatch cluster/train.slurm configs/<name>.yaml
#   (or: make hpc-train CONFIG=configs/<name>.yaml)
# Override resources at submit time, e.g. sbatch --time=08:00:00 --mem=64G cluster/train.slurm ...
#SBATCH --job-name=train
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

CONFIG="${1:?usage: sbatch cluster/train.slurm configs/<name>.yaml}"
VENV_DIR="${VENV_DIR:-$HOME/venvs/eventflow}"

# Slurm starts the job in the directory you submitted from (the repo root).
cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG" >&2; exit 1; }
source "$VENV_DIR/bin/activate"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1   # so the .out log updates live

echo "Job: $SLURM_JOB_ID  Node: $(hostname)  Config: $CONFIG  Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv

python -m eventflow.train --config "$CONFIG"

echo "Finished: $(date)"
