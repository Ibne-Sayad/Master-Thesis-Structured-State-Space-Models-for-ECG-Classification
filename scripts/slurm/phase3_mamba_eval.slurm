#!/usr/bin/env bash
# Run full Phase 3 Mamba cross-dataset evaluation on an HPC GPU node.
#
# Submit from the repository root:
#   sbatch scripts/slurm/phase3_mamba_eval.slurm

#SBATCH --job-name=phase3_mamba_eval
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/phase3/phase3_mamba_eval_%j.out
#SBATCH --error=logs/phase3/phase3_mamba_eval_%j.err

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

mkdir -p logs/phase3 results/phase3_cross_dataset

echo "=== Phase 3 Mamba cross-dataset evaluation ==="
echo "date=$(date)"
echo "hostname=$(hostname)"
echo "user=$(whoami)"
echo "pwd=$(pwd)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none}"
echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-none}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-none}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-none}"

echo "=== Modules before load ==="
module list || true

# FAU/NHR module names can differ by cluster.
# Uncomment/edit these after checking `module avail python`, `module avail cuda`, and `module avail pytorch`.
# module load python
# module load cuda
# module load pytorch

echo "=== Modules after load ==="
module list || true

if [[ -d ".venv" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

echo "=== Runtime check ==="
which python
python --version
nvidia-smi || true
python -c "import torch; print('torch:', torch.__version__); print('cuda:', torch.cuda.is_available()); print('device_count:', torch.cuda.device_count()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

COMMAND=(python scripts/run_phase3_mamba_eval.py --batch-size 64)

echo "=== Evaluation command ==="
printf '%q ' "${COMMAND[@]}"
echo

"${COMMAND[@]}"

echo "=== Job finished ==="
echo "date=$(date)"
