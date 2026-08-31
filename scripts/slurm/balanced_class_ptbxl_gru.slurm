#!/usr/bin/env bash
# Run exactly one controlled PTB-XL GRU balanced-class experiment.

#SBATCH --job-name=balanced_ptbxl_gru
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/balanced_class/%x_%j.out
#SBATCH --error=logs/balanced_class/%x_%j.err

set -euo pipefail

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
cd "${REPO_ROOT}"

CONFIG="configs/balanced_class_ptbxl_gru.yaml"
OUTPUT_DIR="runs/balanced_class/ptbxl/gru"
[[ -f "${CONFIG}" ]] || fail "Configuration is missing: ${CONFIG}"
[[ -f ".venv/bin/activate" ]] || fail "Linux project environment .venv/bin/activate is missing"
[[ ! -e "${OUTPUT_DIR}/test_metrics.json" ]] || fail "Experiment is already complete: ${OUTPUT_DIR}"
mkdir -p logs/balanced_class

RESUME_ARGS=()
if [[ -f "${OUTPUT_DIR}/last.pt" ]]; then
  RESUME_ARGS+=(--resume)
elif [[ -d "${OUTPUT_DIR}" ]] && find "${OUTPUT_DIR}" -mindepth 1 -print -quit | grep -q .; then
  fail "Non-empty output exists without last.pt: ${OUTPUT_DIR}"
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "=== Balanced-class PTB-XL GRU training ==="
echo "date=$(date --iso-8601=seconds)"
echo "hostname=$(hostname)"
echo "pwd=$(pwd)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none}"
echo "resume=${RESUME_ARGS[*]:-false}"

which python
python --version
nvidia-smi
python - <<'PY'
import torch

print(f"torch={torch.__version__}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"cuda_device_count={torch.cuda.device_count()}")
if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
    raise SystemExit("Expected exactly one visible CUDA GPU")
print(f"gpu={torch.cuda.get_device_name(0)}")
PY

python scripts/run_balanced_class_experiment.py \
  --config "${CONFIG}" \
  "${RESUME_ARGS[@]}"

for output_file in \
  config_used.yaml balance_metadata.json sampling_history.json \
  history.json history.csv best.pt last.pt test_metrics.json
do
  [[ -s "${OUTPUT_DIR}/${output_file}" ]] \
    || fail "Expected output is missing or empty: ${OUTPUT_DIR}/${output_file}"
done

echo "=== Job finished successfully ==="
echo "date=$(date --iso-8601=seconds)"
echo "output_dir=${OUTPUT_DIR}"
