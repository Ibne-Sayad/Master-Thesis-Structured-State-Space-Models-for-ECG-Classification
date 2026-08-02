#!/usr/bin/env bash
# Submit one parameterized Phase 4 job through the generic Slurm script.

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  scripts/submit_phase4.sh \
    --model MODEL --source DATASET --target DATASET \
    --fraction {1|5|10|25|100} --seed SEED \
    [--partition PARTITION] [--gres GRES] [--time HH:MM:SS] [--checkpoint PATH]

Environment defaults:
  PARTITION=work
  GPU_GRES=derived from PARTITION
  TIME_LIMIT=12:00:00
  CONFIG_TEMPLATE=configs/phase4_finetune.yaml
  CHECKPOINT_REGISTRY=configs/phase4_checkpoints.yaml
  SBATCH_COMMAND=sbatch.tinygpu (or sbatch when sbatch.tinygpu is unavailable)
EOF
}

MODEL=""
SOURCE_DATASET=""
TARGET_DATASET=""
TARGET_FRACTION=""
SEED=""
PARTITION="${PARTITION:-work}"
GPU_GRES="${GPU_GRES:-}"
TIME_LIMIT="${TIME_LIMIT:-12:00:00}"
CHECKPOINT="${CHECKPOINT:-}"
CONFIG_TEMPLATE="${CONFIG_TEMPLATE:-configs/phase4_finetune.yaml}"
CHECKPOINT_REGISTRY="${CHECKPOINT_REGISTRY:-configs/phase4_checkpoints.yaml}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="${2:?Missing value for --model}"; shift 2 ;;
    --source) SOURCE_DATASET="${2:?Missing value for --source}"; shift 2 ;;
    --target) TARGET_DATASET="${2:?Missing value for --target}"; shift 2 ;;
    --fraction) TARGET_FRACTION="${2:?Missing value for --fraction}"; shift 2 ;;
    --seed) SEED="${2:?Missing value for --seed}"; shift 2 ;;
    --partition) PARTITION="${2:?Missing value for --partition}"; shift 2 ;;
    --gres) GPU_GRES="${2:?Missing value for --gres}"; shift 2 ;;
    --time) TIME_LIMIT="${2:?Missing value for --time}"; shift 2 ;;
    --checkpoint) CHECKPOINT="${2:?Missing value for --checkpoint}"; shift 2 ;;
    --config-template) CONFIG_TEMPLATE="${2:?Missing value for --config-template}"; shift 2 ;;
    --checkpoint-registry) CHECKPOINT_REGISTRY="${2:?Missing value for --checkpoint-registry}"; shift 2 ;;
    --help|-h) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for required in MODEL SOURCE_DATASET TARGET_DATASET TARGET_FRACTION SEED; do
  [[ -n "${!required}" ]] || {
    echo "ERROR: Missing required parameter ${required}" >&2
    usage >&2
    exit 2
  }
done

SAFE_TOKEN_REGEX='^[A-Za-z0-9][A-Za-z0-9_.-]*$'
for token in MODEL SOURCE_DATASET TARGET_DATASET PARTITION; do
  [[ "${!token}" =~ ${SAFE_TOKEN_REGEX} ]] || {
    echo "ERROR: Unsafe ${token}: ${!token}" >&2
    exit 2
  }
done
[[ "${TARGET_FRACTION}" =~ ^(1|5|10|25|100)$ ]] || {
  echo "ERROR: --fraction must be one of 1, 5, 10, 25, or 100" >&2
  exit 2
}
[[ "${SEED}" =~ ^[0-9]+$ ]] || {
  echo "ERROR: --seed must be a non-negative integer" >&2
  exit 2
}
TIME_LIMIT_REGEX='^([0-9]+-)?[0-9]{1,2}:[0-9]{2}:[0-9]{2}$'
[[ "${TIME_LIMIT}" =~ ${TIME_LIMIT_REGEX} ]] || {
  echo "ERROR: --time must use HH:MM:SS or D-HH:MM:SS" >&2
  exit 2
}

if [[ -z "${GPU_GRES}" ]]; then
  case "${PARTITION}" in
    work) GPU_GRES="gpu:1" ;;
    a100) GPU_GRES="gpu:a100:1" ;;
    v100) GPU_GRES="gpu:v100:1" ;;
    rtx3080) GPU_GRES="gpu:rtx3080:1" ;;
    *)
      echo "ERROR: No automatic GPU GRES mapping for partition ${PARTITION}." >&2
      echo "Specify it explicitly with --gres or GPU_GRES." >&2
      exit 2
      ;;
  esac
fi
[[ "${GPU_GRES}" =~ ^gpu(:[A-Za-z0-9_.-]+)?:[1-9][0-9]*$ ]] || {
  echo "ERROR: Invalid GPU GRES: ${GPU_GRES}" >&2
  exit 2
}

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

SLURM_SCRIPT="scripts/slurm/phase4_finetune.slurm"
[[ -f "${SLURM_SCRIPT}" ]] || {
  echo "ERROR: Missing generic Slurm script: ${SLURM_SCRIPT}" >&2
  exit 1
}
mkdir -p logs/phase4

if [[ -n "${SBATCH_COMMAND:-}" ]]; then
  read -r -a SBATCH_BIN <<<"${SBATCH_COMMAND}"
elif command -v sbatch.tinygpu >/dev/null 2>&1; then
  SBATCH_BIN=(sbatch.tinygpu)
else
  SBATCH_BIN=(sbatch)
fi

TRANSFER="${SOURCE_DATASET}_to_${TARGET_DATASET}"
JOB_NAME="p4_${MODEL}_${TRANSFER}_f${TARGET_FRACTION}_s${SEED}"
LOG_PREFIX="logs/phase4/${JOB_NAME}_%j"

export MODEL SOURCE_DATASET TARGET_DATASET TARGET_FRACTION SEED
export PARTITION GPU_GRES TIME_LIMIT CHECKPOINT CONFIG_TEMPLATE CHECKPOINT_REGISTRY

echo "Submitting ${JOB_NAME}"
echo "  partition=${PARTITION}"
echo "  gres=${GPU_GRES}"
echo "  time_limit=${TIME_LIMIT}"
echo "  config_template=${CONFIG_TEMPLATE}"
echo "  checkpoint=${CHECKPOINT:-registry:${MODEL}/${SOURCE_DATASET}}"

"${SBATCH_BIN[@]}" \
  --job-name="${JOB_NAME}" \
  --partition="${PARTITION}" \
  --gres="${GPU_GRES}" \
  --time="${TIME_LIMIT}" \
  --output="${LOG_PREFIX}.out" \
  --error="${LOG_PREFIX}.err" \
  --export=ALL \
  "${SLURM_SCRIPT}"
