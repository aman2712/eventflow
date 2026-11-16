#!/usr/bin/env bash
# Run several configs one after another in a single job (the student QOS allows 2 running jobs).
# Each argument is a config path, optionally with a model seed: configs/x.yaml or configs/x.yaml:1
# Submit from the repo root, e.g.
#   sbatch cluster/run_configs.slurm configs/compare/prior.yaml configs/compare/hgb_stage2.yaml
#   sbatch --gres=gpu:1 cluster/run_configs.slurm configs/compare/gru_no_burn_in.yaml:0 configs/compare/gru_no_burn_in.yaml:1
# No GPU by default; add --gres=gpu:1 for sequence models. Override --cpus-per-task / --mem as needed.
#SBATCH --job-name=configs
#SBATCH --partition=ws-ia
#SBATCH --cpus-per-task=12
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
[[ $# -gt 0 ]] || { echo "usage: sbatch cluster/run_configs.slurm CONFIG[:SEED] ..." >&2; exit 1; }
VENV_DIR="${VENV_DIR:-$HOME/venvs/eventflow}"
cd "${SLURM_SUBMIT_DIR:-.}"
source "$VENV_DIR/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export PYTHONUNBUFFERED=1

echo "Job: ${SLURM_JOB_ID:-local}  Node: $(hostname)  CPUs: ${SLURM_CPUS_PER_TASK:-?}  Started: $(date)"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name --format=csv,noheader || true

for spec in "$@"; do
    config="${spec%%:*}"
    [[ -f "$config" ]] || { echo "config not found: $config" >&2; exit 1; }
    if [[ "$spec" == *:* ]]; then
        echo "=== $config seed ${spec##*:}  $(date)"
        python -m eventflow.train --config "$config" --seed "${spec##*:}"
    else
        echo "=== $config  $(date)"
        python -m eventflow.train --config "$config"
    fi
done
echo "Finished: $(date)"
