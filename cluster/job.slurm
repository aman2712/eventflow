#!/usr/bin/env bash
# The one Slurm job: runs `python -m eventflow <arguments>` from the repo root on the cluster.
# In a job array, each array task runs task $SLURM_ARRAY_TASK_ID of the study.
# Submit it with `make hpc` (Makefile), which sizes the array and adds a GPU when asked, e.g.
#   make hpc STUDY=configs/studies/gru_inputs.yaml GPU=1
# or by hand from the repo root on the cluster:
#   sbatch --array=0-29 --gres=gpu:1 cluster/job.slurm study configs/studies/gru_inputs.yaml
#
# Student QOS on ws-ia: 2 running jobs, about 64 GB of memory and 24-32 CPUs per user; more wait in the queue.
#SBATCH --job-name=eventflow
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
source "${VENV_DIR:-$HOME/venvs/eventflow}/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD/src"          # this checkout's code, whatever the venv has installed

echo "job ${SLURM_JOB_ID:-local} task ${SLURM_ARRAY_TASK_ID:--} on $(hostname), $(date): $*"
if [[ -n "${SLURM_JOB_GPUS:-${CUDA_VISIBLE_DEVICES:-}}" ]]; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    python -c "import torch, sys; sys.exit(not torch.cuda.is_available())" \
        || { echo "a GPU was requested but torch cannot see it; refusing to train on the CPU" >&2; exit 1; }
fi

python -m eventflow "$@" ${SLURM_ARRAY_TASK_ID:+--task "$SLURM_ARRAY_TASK_ID"}
echo "finished $(date)"
