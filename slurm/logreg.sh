#!/bin/bash
# The simple classical model (DECISIONS.md D17): logistic regression on the eight history groups,
# one run per regularisation strength C. Each run logs one row to results/experiments.csv and saves
# its out-of-fold predictions to results/oof/logreg_C<C>.npz.
#
#   sbatch slurm/logreg.sh            (from the repo root, with .venv set up)
#
#SBATCH --job-name=logreg
#SBATCH --partition=ws-ia
#SBATCH --array=0-3%2
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=10:00:00
#SBATCH --output=logs/logreg_%a.log

set -euo pipefail
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

C_VALUES=(0.001 0.01 0.1 1.0)
C=${C_VALUES[$SLURM_ARRAY_TASK_ID]}

echo "task $SLURM_ARRAY_TASK_ID: C=$C on $(hostname), $SLURM_CPUS_PER_TASK cpus"
.venv/bin/python -m eventflow.train --config configs/logreg_stage2.yaml --name "logreg_C$C" --set "params.C=$C"
