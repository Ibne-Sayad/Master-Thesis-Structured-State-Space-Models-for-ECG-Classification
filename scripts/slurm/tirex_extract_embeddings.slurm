#!/usr/bin/env bash
# Extract all three canonical splits for one dataset. Submit as an array:
#   sbatch --array=0-2 scripts/slurm/tirex_extract_embeddings.slurm

#SBATCH --job-name=tirex_embed
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/tirex/tirex_embed_%A_%a.out
#SBATCH --error=logs/tirex/tirex_embed_%A_%a.err

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p logs/tirex runs/tirex_zero_shot_classification

DATASETS=(ptbxl cpsc2018 chapman_shaoxing)
DATASET="${DATASETS[${SLURM_ARRAY_TASK_ID:?Submit with --array=0-2}]}"

if [[ -d ".venv-tirex" ]]; then
  # shellcheck disable=SC1091
  source .venv-tirex/bin/activate
fi

MODEL_ARGS=()
if [[ -n "${TIREX_MODEL_PATH:-}" ]]; then
  MODEL_ARGS+=(--model-path "${TIREX_MODEL_PATH}")
fi
if [[ -n "${TIREX_CACHE_DIR:-}" ]]; then
  MODEL_ARGS+=(--cache-dir "${TIREX_CACHE_DIR}")
fi
if [[ -n "${TIREX_REVISION:-}" ]]; then
  MODEL_ARGS+=(--revision "${TIREX_REVISION}")
fi

echo "dataset=${DATASET} job=${SLURM_JOB_ID:-none} host=$(hostname) date=$(date)"
python -c "import torch, tirex; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('tirex', getattr(tirex, '__version__', 'unknown'))"
nvidia-smi || true

for SPLIT in train val test; do
  python scripts/extract_tirex_embeddings.py \
    --dataset "${DATASET}" \
    --split "${SPLIT}" \
    --backend "${TIREX_BACKEND:-torch}" \
    --resume \
    "${MODEL_ARGS[@]}"
done
