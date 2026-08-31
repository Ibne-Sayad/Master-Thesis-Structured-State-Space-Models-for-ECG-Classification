#!/usr/bin/env bash
# Train/evaluate three source heads after every embedding job completes:
#   sbatch --dependency=afterok:<embedding_array_job_id> --array=0-2 scripts/slurm/tirex_train_evaluate.slurm

#SBATCH --job-name=tirex_head
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/tirex/tirex_head_%A_%a.out
#SBATCH --error=logs/tirex/tirex_head_%A_%a.err

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs/tirex runs/tirex_zero_shot_classification

SOURCES=(ptbxl cpsc2018 chapman_shaoxing)
SOURCE="${SOURCES[${SLURM_ARRAY_TASK_ID:?Submit with --array=0-2}]}"

if [[ -d ".venv-tirex" ]]; then
  # shellcheck disable=SC1091
  source .venv-tirex/bin/activate
fi

echo "source=${SOURCE} job=${SLURM_JOB_ID:-none} host=$(hostname) date=$(date)"
python scripts/train_evaluate_tirex_head.py --source "${SOURCE}" --resume --device cpu
