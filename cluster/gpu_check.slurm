#!/usr/bin/env bash
# Smoke test: confirms the venv works on a GPU node and torch can see the GPU.
# Submit from the repo root:  sbatch cluster/gpu_check.slurm   (or: make hpc-gpu-check)
#SBATCH --job-name=gpu_check
#SBATCH --partition=ws-ia
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

VENV_DIR="${VENV_DIR:-$HOME/venvs/eventflow}"
source "$VENV_DIR/bin/activate"

echo "Job: $SLURM_JOB_ID  Node: $(hostname)  Started: $(date)"
nvidia-smi

python - <<'EOF'
import torch
print("torch", torch.__version__, "| CUDA build", torch.version.cuda)
print("cuda available:", torch.cuda.is_available())
assert torch.cuda.is_available(), "torch cannot see a GPU"
print("device:", torch.cuda.get_device_name(0))
x = torch.randn(4096, 4096, device="cuda")
print("matmul ok, checksum:", float((x @ x).sum()))
EOF

echo "Finished: $(date)"
