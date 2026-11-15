#!/bin/bash
# A deep sequence model (models/gru.py, models/transformer.py) with three model seeds, one array
# task each. Folds and validation rows are the same for every seed and every model, so seeds and
# models can be compared, and averaged, on identical rows (D12, D18).
# Each run logs a raw and a temperature-scaled row to results/experiments.csv and saves its
# out-of-fold predictions to results/oof/<config name>__seed<N>.npz.
#
#   sbatch -J transformer slurm/sequence_model.sh configs/stage4/transformer.yaml
#   sbatch -J gru slurm/sequence_model.sh configs/stage4/gru.yaml
#
# (from the repo root, with .venv set up; -J names the log, logs/<name>_<seed>.log)
#
#SBATCH --job-name=sequence_model
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%a.log

set -euo pipefail
CONFIG=${1:?usage: sbatch -J <name> slurm/sequence_model.sh <config>}
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src"     # this checkout's code, even if the environment has another one installed

echo "$CONFIG, seed $SLURM_ARRAY_TASK_ID on $(hostname), $SLURM_CPUS_PER_TASK cpus, started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" \
    || { echo "torch cannot see a GPU; refusing to train on the CPU" >&2; exit 1; }
.venv/bin/python -m eventflow.train --config "$CONFIG" --seed "$SLURM_ARRAY_TASK_ID"
echo "finished $(date)"
