#!/usr/bin/env bash
# Generic Phase 4 fine-tuning job. Prefer scripts/submit_phase4.sh so scheduler
# options, job names, and log names are derived from the experiment parameters.

#SBATCH --job-name=phase4_finetune
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/phase4/%x_%j.out
#SBATCH --error=logs/phase4/%x_%j.err

set -euo pipefail

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

MODEL="${MODEL:?Set MODEL (gru, mamba, or resnet1d)}"
SOURCE_DATASET="${SOURCE_DATASET:-${SOURCE:-}}"
TARGET_DATASET="${TARGET_DATASET:-${TARGET:-}}"
TARGET_FRACTION="${TARGET_FRACTION:-${FRACTION:-}}"
SEED="${SEED:?Set SEED}"
CONFIG_TEMPLATE="${CONFIG_TEMPLATE:-configs/phase4_finetune.yaml}"
CHECKPOINT_REGISTRY="${CHECKPOINT_REGISTRY:-configs/phase4_checkpoints.yaml}"
CHECKPOINT="${CHECKPOINT:-}"
TIME_LIMIT="${TIME_LIMIT:-${SLURM_TIMELIMIT:-12:00:00}}"
PARTITION="${PARTITION:-${SLURM_JOB_PARTITION:-work}}"
GPU_GRES="${GPU_GRES:-gpu:1}"
RESUME="${RESUME:-false}"

[[ -n "${SOURCE_DATASET}" ]] || fail "Set SOURCE_DATASET or SOURCE"
[[ -n "${TARGET_DATASET}" ]] || fail "Set TARGET_DATASET or TARGET"
[[ -n "${TARGET_FRACTION}" ]] || fail "Set TARGET_FRACTION or FRACTION"

SAFE_TOKEN_REGEX='^[A-Za-z0-9][A-Za-z0-9_.-]*$'
[[ "${MODEL}" =~ ${SAFE_TOKEN_REGEX} ]] || fail "Unsafe MODEL: ${MODEL}"
[[ "${SOURCE_DATASET}" =~ ${SAFE_TOKEN_REGEX} ]] || fail "Unsafe source dataset: ${SOURCE_DATASET}"
[[ "${TARGET_DATASET}" =~ ${SAFE_TOKEN_REGEX} ]] || fail "Unsafe target dataset: ${TARGET_DATASET}"
[[ "${TARGET_FRACTION}" =~ ^(1|5|10|25|100)$ ]] \
  || fail "TARGET_FRACTION must be one of 1, 5, 10, 25, or 100"
[[ "${SEED}" =~ ^[0-9]+$ ]] || fail "SEED must be a non-negative integer"
[[ "${RESUME}" == "true" || "${RESUME}" == "false" ]] \
  || fail "RESUME must be true or false"

REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
cd "${REPO_ROOT}"

echo "=== Environment setup ==="
if command -v module >/dev/null 2>&1; then
  module list || true
  if [[ -n "${PHASE4_MODULES:-}" ]]; then
    # shellcheck disable=SC2086
    module load ${PHASE4_MODULES}
  fi
  module list || true
fi

[[ -f ".venv/bin/activate" ]] \
  || fail "Linux project environment .venv/bin/activate is missing"
# shellcheck disable=SC1091
source .venv/bin/activate

for required_file in \
  "${CONFIG_TEMPLATE}" \
  "${CHECKPOINT_REGISTRY}" \
  "scripts/phase4_hpc.py" \
  "scripts/run_phase4_finetune.py"
do
  [[ -f "${required_file}" ]] || fail "Required file is missing: ${required_file}"
done

if [[ -z "${CHECKPOINT}" ]]; then
  CHECKPOINT="$(
    python scripts/phase4_hpc.py resolve-checkpoint \
      --registry "${CHECKPOINT_REGISTRY}" \
      --model "${MODEL}" \
      --source "${SOURCE_DATASET}"
  )"
fi
[[ -f "${CHECKPOINT}" ]] || fail "Pretrained checkpoint is missing: ${CHECKPOINT}"

OUTPUT_ROOT="$(
  python scripts/phase4_hpc.py resolve-output-root \
    --config-template "${CONFIG_TEMPLATE}"
)"
TRANSFER="${SOURCE_DATASET}_to_${TARGET_DATASET}"
RUN_NAME="p4_${MODEL}_${TRANSFER}_f${TARGET_FRACTION}_s${SEED}"
OUTPUT_DIR="${OUTPUT_ROOT}/${TRANSFER}/${MODEL}/frac_${TARGET_FRACTION}/seed_${SEED}"
SPLIT_DIR="${OUTPUT_ROOT}/splits/${TRANSFER}/seed_${SEED}"
RUNTIME_CONFIG="${OUTPUT_DIR}/submission_config.yaml"
SUBMISSION_METADATA="${OUTPUT_DIR}/submission_metadata.json"
SPLIT_LOCK_DIR="${OUTPUT_ROOT}/splits/.locks"

mkdir -p "${OUTPUT_DIR}" "${SPLIT_LOCK_DIR}"

[[ ! -e "${OUTPUT_DIR}/test_metrics.json" ]] \
  || fail "Completed output already exists: ${OUTPUT_DIR}/test_metrics.json"

command -v flock >/dev/null 2>&1 \
  || fail "flock is required for safe concurrent Phase 4 submissions"

exec 8>"${OUTPUT_DIR}/.job.lock"
flock -n 8 || fail "Another job is already using ${OUTPUT_DIR}"

START_EPOCH_SECONDS="$(date +%s)"
START_TIMESTAMP="$(date --iso-8601=seconds)"
PHASE4_GIT_COMMIT="$(git rev-parse HEAD 2>/dev/null || echo unknown)"
export PHASE4_GIT_COMMIT TIME_LIMIT PARTITION GPU_GRES

echo "=== Phase 4 parameterized fine-tuning ==="
echo "start_time=${START_TIMESTAMP}"
echo "hostname=$(hostname)"
echo "user=$(whoami)"
echo "pwd=$(pwd)"
echo "git_commit=${PHASE4_GIT_COMMIT}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-none}"
echo "SLURM_JOB_NAME=${SLURM_JOB_NAME:-none}"
echo "SLURM_JOB_PARTITION=${SLURM_JOB_PARTITION:-none}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-none}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-none}"
echo "requested_partition=${PARTITION}"
echo "requested_gres=${GPU_GRES}"
echo "requested_time_limit=${TIME_LIMIT}"
echo "model=${MODEL}"
echo "source_dataset=${SOURCE_DATASET}"
echo "target_dataset=${TARGET_DATASET}"
echo "target_fraction=${TARGET_FRACTION}"
echo "seed=${SEED}"
echo "resume=${RESUME}"
echo "config_template=${CONFIG_TEMPLATE}"
echo "runtime_config=${RUNTIME_CONFIG}"
echo "checkpoint_registry=${CHECKPOINT_REGISTRY}"
echo "checkpoint=${CHECKPOINT}"
echo "split_dir=${SPLIT_DIR}"
echo "output_dir=${OUTPUT_DIR}"

if [[ "${SLURM_JOB_PARTITION:-${PARTITION}}" != "${PARTITION}" ]]; then
  fail "Requested PARTITION=${PARTITION}, but Slurm allocated ${SLURM_JOB_PARTITION}"
fi

echo "=== Preflight: runtime config, checkpoint, splits, and metadata ==="
exec 9>"${SPLIT_LOCK_DIR}/${TRANSFER}_seed_${SEED}.lock"
flock 9
python scripts/phase4_hpc.py prepare \
  --config-template "${CONFIG_TEMPLATE}" \
  --runtime-config "${RUNTIME_CONFIG}" \
  --submission-metadata "${SUBMISSION_METADATA}" \
  --model "${MODEL}" \
  --source "${SOURCE_DATASET}" \
  --target "${TARGET_DATASET}" \
  --fraction "${TARGET_FRACTION}" \
  --seed "${SEED}" \
  --checkpoint "${CHECKPOINT}"
flock -u 9

for required_file in \
  "${RUNTIME_CONFIG}" \
  "${CHECKPOINT}" \
  "${SPLIT_DIR}/1_percent.csv" \
  "${SPLIT_DIR}/5_percent.csv" \
  "${SPLIT_DIR}/10_percent.csv" \
  "${SPLIT_DIR}/25_percent.csv" \
  "${SPLIT_DIR}/100_percent.csv" \
  "${SPLIT_DIR}/metadata.json" \
  "${SUBMISSION_METADATA}"
do
  [[ -s "${required_file}" ]] || fail "Required input is missing or empty: ${required_file}"
done

echo "=== CUDA runtime ==="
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

echo "=== Fine-tuning command ==="
COMMAND=(
  python
  scripts/run_phase4_finetune.py
  --config
  "${RUNTIME_CONFIG}"
  --mode
  finetune
)
if [[ "${RESUME}" == "true" ]]; then
  COMMAND+=(--resume)
fi
printf '%q ' "${COMMAND[@]}"
echo
"${COMMAND[@]}"

echo "=== Postflight: required outputs ==="
for output_file in \
  "${OUTPUT_DIR}/config_used.yaml" \
  "${OUTPUT_DIR}/submission_config.yaml" \
  "${OUTPUT_DIR}/submission_metadata.json" \
  "${OUTPUT_DIR}/selected_target_train_samples.csv" \
  "${OUTPUT_DIR}/history.json" \
  "${OUTPUT_DIR}/history.csv" \
  "${OUTPUT_DIR}/train_history.csv" \
  "${OUTPUT_DIR}/best.pt" \
  "${OUTPUT_DIR}/last.pt" \
  "${OUTPUT_DIR}/test_metrics.json"
do
  [[ -s "${output_file}" ]] || fail "Expected output is missing or empty: ${output_file}"
done

python scripts/phase4_hpc.py postflight \
  --config-template "${CONFIG_TEMPLATE}" \
  --runtime-config "${RUNTIME_CONFIG}" \
  --submission-metadata "${SUBMISSION_METADATA}" \
  --model "${MODEL}" \
  --source "${SOURCE_DATASET}" \
  --target "${TARGET_DATASET}" \
  --fraction "${TARGET_FRACTION}" \
  --seed "${SEED}" \
  --checkpoint "${CHECKPOINT}"

END_EPOCH_SECONDS="$(date +%s)"
echo "=== Job finished successfully ==="
echo "end_time=$(date --iso-8601=seconds)"
echo "wall_time_seconds=$((END_EPOCH_SECONDS - START_EPOCH_SECONDS))"
echo "run_name=${RUN_NAME}"
echo "best_checkpoint=${OUTPUT_DIR}/best.pt"
echo "output_dir=${OUTPUT_DIR}"
