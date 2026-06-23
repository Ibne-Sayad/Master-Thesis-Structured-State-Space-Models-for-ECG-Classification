#!/usr/bin/env bash
# Run one Phase 2 ECG baseline job on an HPC GPU node.
#
# Submit examples:
#   sbatch scripts/phase2_hpc_single.sh ptbxl lstm
#   sbatch scripts/phase2_hpc_single.sh ptbxl mamba
#   sbatch --partition=tinygpu scripts/phase2_hpc_single.sh ptbxl patchtst
#
# Optional environment overrides:
#   EPOCHS=1 MAX_TRAIN_SAMPLES=1000 MAX_VAL_SAMPLES=300 MAX_TEST_SAMPLES=300 sbatch scripts/phase2_hpc_single.sh ptbxl lstm
#   BATCH_SIZE=16 OUTPUT_ROOT=/path/to/runs sbatch scripts/phase2_hpc_single.sh cpsc2018 resnet1d
#   D_MODEL=256 NUM_LAYERS=6 D_STATE=32 sbatch scripts/phase2_hpc_single.sh ptbxl mamba
#   HIDDEN_SIZE=256 NUM_LAYERS=3 DROPOUT=0.2 sbatch scripts/phase2_hpc_single.sh ptbxl gru

#SBATCH --job-name=phase2_ecg
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/phase2_%x_%j.out
#SBATCH --error=logs/phase2_%x_%j.err

set -euo pipefail

DATASET="${1:-ptbxl}"
MODEL="${2:-lstm}"

CONFIG="${CONFIG:-configs/ecg_3_datasets.yaml}"
OUTPUT_ROOT="${OUTPUT_ROOT:-runs/phase2}"

EXPERIMENT_NAME="${EXPERIMENT_NAME:-${MODEL}}"
if [[ "${EXPERIMENT_NAME}" == "${MODEL}" && "${MODEL}" == "gru" ]]; then
  if [[ -n "${HIDDEN_SIZE:-}" || -n "${NUM_LAYERS:-}" || -n "${DROPOUT:-}" || -n "${BIDIRECTIONAL:-}" ]]; then
    EXPERIMENT_NAME="gru_h${HIDDEN_SIZE:-128}_l${NUM_LAYERS:-2}"
  fi
fi
if [[ "${EXPERIMENT_NAME}" == "${MODEL}" && "${MODEL}" == "mamba" ]]; then
  if [[ -n "${D_MODEL:-}" || -n "${NUM_LAYERS:-}" || -n "${D_STATE:-}" || -n "${D_CONV:-}" || -n "${EXPAND:-}" || -n "${DROPOUT:-}" ]]; then
    EXPERIMENT_NAME="mamba_d${D_MODEL:-128}_l${NUM_LAYERS:-4}_s${D_STATE:-16}"
  fi
fi

OUTPUT_DIR="${OUTPUT_ROOT}/${DATASET}/${EXPERIMENT_NAME}"

mkdir -p logs "${OUTPUT_DIR}"

echo "=== Phase 2 HPC job ==="
echo "date=$(date)"
echo "hostname=$(hostname)"
echo "user=$(whoami)"
echo "pwd=$(pwd)"
echo "dataset=${DATASET}"
echo "model=${MODEL}"
echo "experiment_name=${EXPERIMENT_NAME}"
echo "config=${CONFIG}"
echo "output_dir=${OUTPUT_DIR}"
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

COMMAND=(python src/training/train.py --config "${CONFIG}" --model "${MODEL}" --dataset "${DATASET}" --output-dir "${OUTPUT_DIR}")

if [[ -n "${EPOCHS:-}" ]]; then
  COMMAND+=(--epochs "${EPOCHS}")
fi
if [[ -n "${BATCH_SIZE:-}" ]]; then
  COMMAND+=(--batch-size "${BATCH_SIZE}")
fi
if [[ -n "${MAX_TRAIN_SAMPLES:-}" ]]; then
  COMMAND+=(--max-train-samples "${MAX_TRAIN_SAMPLES}")
fi
if [[ -n "${MAX_VAL_SAMPLES:-}" ]]; then
  COMMAND+=(--max-val-samples "${MAX_VAL_SAMPLES}")
fi
if [[ -n "${MAX_TEST_SAMPLES:-}" ]]; then
  COMMAND+=(--max-test-samples "${MAX_TEST_SAMPLES}")
fi
if [[ -n "${HIDDEN_SIZE:-}" ]]; then
  COMMAND+=(--hidden-size "${HIDDEN_SIZE}")
fi
if [[ -n "${NUM_LAYERS:-}" ]]; then
  COMMAND+=(--num-layers "${NUM_LAYERS}")
fi
if [[ -n "${DROPOUT:-}" ]]; then
  COMMAND+=(--dropout "${DROPOUT}")
fi
if [[ -n "${BIDIRECTIONAL:-}" ]]; then
  COMMAND+=(--bidirectional "${BIDIRECTIONAL}")
fi
if [[ -n "${D_MODEL:-}" ]]; then
  COMMAND+=(--d-model "${D_MODEL}")
fi
if [[ -n "${D_STATE:-}" ]]; then
  COMMAND+=(--d-state "${D_STATE}")
fi
if [[ -n "${D_CONV:-}" ]]; then
  COMMAND+=(--d-conv "${D_CONV}")
fi
if [[ -n "${EXPAND:-}" ]]; then
  COMMAND+=(--expand "${EXPAND}")
fi

echo "=== Training command ==="
printf '%q ' "${COMMAND[@]}"
echo

"${COMMAND[@]}"

echo "=== Job finished ==="
echo "date=$(date)"
