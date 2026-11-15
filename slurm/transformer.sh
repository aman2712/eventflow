#!/bin/bash
# The attention-based deep model (models/transformer.py): configs/stage4/transformer.yaml with three
# model seeds, one array task each. Folds and validation rows are the same for every seed, so the
# seeds can be compared, and averaged, paired with each other and with the GRU (D12).
# Each run logs a raw and a temperature-scaled row to results/experiments.csv and saves its
# out-of-fold predictions to results/oof/transformer__seed<N>.npz.
#
#   sbatch slurm/transformer.sh                    (from the repo root, with .venv set up)
#
#SBATCH --job-name=transformer
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=logs/transformer_%a.log

set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src"     # this checkout's code, even if the environment has another one installed

echo "seed $SLURM_ARRAY_TASK_ID on $(hostname), $SLURM_CPUS_PER_TASK cpus, started $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
.venv/bin/python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" \
    || { echo "torch cannot see a GPU; refusing to train on the CPU" >&2; exit 1; }
.venv/bin/python -m eventflow.train --config configs/stage4/transformer.yaml --seed "$SLURM_ARRAY_TASK_ID"
echo "finished $(date)"
