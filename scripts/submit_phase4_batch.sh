#!/usr/bin/env bash
# Run a Phase 4 experiment batch sequentially in one Slurm allocation.

#SBATCH --job-name=phase4_batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/phase4/%x_%j.out
#SBATCH --error=logs/phase4/%x_%j.err

set -euo pipefail

usage() {
  echo "Usage: sbatch scripts/submit_phase4_batch.sh --batch <yaml> [--resume]"
}

BATCH=""
RESUME="false"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --batch) BATCH="${2:?Missing value for --batch}"; shift 2 ;;
    --resume) RESUME="true"; shift ;;
    --help|-h) usage; exit 0 ;;
    *) echo "ERROR: Unknown argument: $1" >&2; usage >&2; exit 2 ;;
  esac
done

[[ -n "${BATCH}" ]] || {
  echo "ERROR: Missing required argument --batch" >&2
  usage >&2
  exit 2
}

REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
cd "${REPO_ROOT}"

[[ -f "${BATCH}" ]] || {
  echo "ERROR: Batch YAML is missing: ${BATCH}" >&2
  exit 1
}
[[ -f ".venv/bin/activate" ]] || {
  echo "ERROR: Linux project environment .venv/bin/activate is missing" >&2
  exit 1
}

# shellcheck disable=SC1091
source .venv/bin/activate

export RESUME
echo "resume=${RESUME}"

python scripts/run_phase4_batch.py \
  --batch "${BATCH}"
