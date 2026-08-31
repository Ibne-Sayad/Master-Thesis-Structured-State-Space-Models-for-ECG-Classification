#!/usr/bin/env bash
# Run exactly one Phase 2 in-domain hybrid experiment.

#SBATCH --job-name=phase2_hybrid
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/phase2/%x_%j.out
#SBATCH --error=logs/phase2/%x_%j.err

set -euo pipefail

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

DATASET="${1:?Usage: phase2_hybrid.slurm DATASET MODEL}"
MODEL="${2:?Usage: phase2_hybrid.slurm DATASET MODEL}"
CONFIG="${CONFIG:-configs/ecg_3_datasets.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/phase2}"
RESUME="${RESUME:-false}"

case "${DATASET}" in
  ptbxl|cpsc2018|chapman_shaoxing) ;;
  *) fail "Unsupported dataset: ${DATASET}" ;;
esac

case "${MODEL}" in
  gru_mamba|mamba_gru|resnet1d_mamba|mamba_resnet1d) ;;
  *) fail "Unsupported hybrid model: ${MODEL}" ;;
esac

case "${RESUME}" in
  true|false) ;;
  *) fail "RESUME must be true or false, got: ${RESUME}" ;;
esac

REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
cd "${REPO_ROOT}"

[[ -f "${CONFIG}" ]] || fail "Configuration is missing: ${CONFIG}"
[[ -f ".venv/bin/activate" ]] \
  || fail "Linux project environment .venv/bin/activate is missing"

OUTPUT_DIR="${OUTPUT_ROOT}/${DATASET}/${MODEL}"
[[ ! -e "${OUTPUT_DIR}/test_metrics.json" ]] \
  || fail "Completed output already exists: ${OUTPUT_DIR}/test_metrics.json"
if [[ "${RESUME}" == "true" ]]; then
  [[ -f "${OUTPUT_DIR}/last.pt" ]] \
    || fail "RESUME=true requires ${OUTPUT_DIR}/last.pt"
elif [[ -d "${OUTPUT_DIR}" ]] && find "${OUTPUT_DIR}" -mindepth 1 -print -quit | grep -q .; then
  fail "Non-empty output directory already exists: ${OUTPUT_DIR}"
fi

mkdir -p logs/phase2 "${OUTPUT_DIR}"

# shellcheck disable=SC1091
source .venv/bin/activate

echo "=== Phase 2 hybrid in-domain training ==="
echo "date=$(date --iso-8601=seconds)"
echo "hostname=$(hostname)"
echo "pwd=$(pwd)"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-none}"
echo "dataset=${DATASET}"
echo "model=${MODEL}"
echo "config=${CONFIG}"
echo "output_dir=${OUTPUT_DIR}"
echo "resume=${RESUME}"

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

RESUME_ARGS=()
if [[ "${RESUME}" == "true" ]]; then
  RESUME_ARGS+=(--resume)
fi

python src/training/train.py \
  --config "${CONFIG}" \
  --model "${MODEL}" \
  --dataset "${DATASET}" \
  --output-dir "${OUTPUT_DIR}" \
  "${RESUME_ARGS[@]}"

for output_file in \
  config_used.yaml \
  history.json \
  history.csv \
  train_history.csv \
  best.pt \
  last.pt \
  test_metrics.json
do
  [[ -s "${OUTPUT_DIR}/${output_file}" ]] \
    || fail "Expected output is missing or empty: ${OUTPUT_DIR}/${output_file}"
done

echo "=== Job finished successfully ==="
echo "date=$(date --iso-8601=seconds)"
echo "output_dir=${OUTPUT_DIR}"
