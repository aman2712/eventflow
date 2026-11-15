#!/usr/bin/env bash
# Run one config with several model seeds (folds stay fixed, so seeds are paired).
# Submit from the repo root:  sbatch cluster/train_seeds.slurm configs/<name>.yaml 0 1 2
#   (or: make hpc-seeds CONFIG=configs/<name>.yaml SEEDS="0 1 2")
#SBATCH --job-name=seeds
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

CONFIG="${1:?usage: sbatch cluster/train_seeds.slurm configs/<name>.yaml SEED [SEED ...]}"
shift
SEEDS=("${@:-0}")
VENV_DIR="${VENV_DIR:-$HOME/venvs/eventflow}"

cd "${SLURM_SUBMIT_DIR:-.}"
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG" >&2; exit 1; }
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1

echo "Job: $SLURM_JOB_ID  Node: $(hostname)  Config: $CONFIG  Seeds: ${SEEDS[*]}  Started: $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

for s in "${SEEDS[@]}"; do
    echo "=== seed $s  $(date)"
    python -m eventflow.train --config "$CONFIG" --seed "$s"
done
echo "Finished: $(date)"
