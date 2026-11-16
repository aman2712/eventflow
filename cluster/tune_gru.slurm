#!/usr/bin/env bash
# GRU tuning (src/eventflow/tune_gru.py): two GPU workers share one Optuna study in results/tuning/;
# the search stops at 80 finished trials across both workers, or after 22 hours.
#
#   sbatch cluster/tune_gru.slurm                         (from the repo root on the HPC)
#   python -m eventflow.tune_gru --config configs/compare/gru_no_burn_in.yaml --report    (afterwards)
#
# Student QOS: 2 running jobs and about 64 GB per user, hence 2 workers x 1 GPU x 30 GB.
#SBATCH --job-name=tune-gru
#SBATCH --partition=ws-ia
#SBATCH --array=0-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=30G
#SBATCH --time=23:00:00
#SBATCH --output=logs/tune_gru_%a_%A.out
#SBATCH --error=logs/tune_gru_%a_%A.err

set -euo pipefail
VENV_DIR="${VENV_DIR:-$HOME/venvs/eventflow}"
cd "${SLURM_SUBMIT_DIR:-.}"
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1

echo "worker ${SLURM_ARRAY_TASK_ID:-0} on $(hostname), started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m eventflow.tune_gru --config configs/compare/gru_no_burn_in.yaml \
    --worker "${SLURM_ARRAY_TASK_ID:-0}" --trials 80 --hours 22 "$@"
echo "finished $(date)"
