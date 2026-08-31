#!/usr/bin/env bash
# Run one independent Phase 3 extension evaluation as a Slurm array task.

#SBATCH --job-name=phase3_ext
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=logs/phase3_extension/%x_%A_%a.out
#SBATCH --error=logs/phase3_extension/%x_%A_%a.err

set -euo pipefail

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

TASK_INDEX="${SLURM_ARRAY_TASK_ID:?Submit this script as an array over indices 0-29}"
BATCH_SIZE="${BATCH_SIZE:-64}"
OUTPUT_ROOT="${OUTPUT_ROOT:-results/phase3_cross_dataset_extension}"

[[ "${TASK_INDEX}" =~ ^([0-9]|[12][0-9])$ ]] \
  || fail "SLURM_ARRAY_TASK_ID must be between 0 and 29"
[[ "${BATCH_SIZE}" =~ ^[1-9][0-9]*$ ]] || fail "BATCH_SIZE must be positive"

REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "${REPO_ROOT}"

[[ -f ".venv/bin/activate" ]] \
  || fail "Linux project environment .venv/bin/activate is missing"
[[ -f "scripts/run_phase3_extension_eval.py" ]] \
  || fail "Phase 3 extension driver is missing"
mkdir -p logs/phase3_extension

# shellcheck disable=SC1091
source .venv/bin/activate

python - <<'PY'
import torch

print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"cuda_device_count={torch.cuda.device_count()}")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected exactly one visible CUDA GPU")
print(f"gpu={torch.cuda.get_device_name(0)}")
PY

python scripts/run_phase3_extension_eval.py \
  --task-index "${TASK_INDEX}" \
  --device cuda \
  --batch-size "${BATCH_SIZE}" \
  --output-root "${OUTPUT_ROOT}"
