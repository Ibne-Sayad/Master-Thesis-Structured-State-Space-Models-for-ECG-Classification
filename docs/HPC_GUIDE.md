# HPC Guide

## Purpose

This document defines the maintained HPC workflow for the thesis project. It
covers access, file placement, environment setup, single-job submission,
monitoring, recovery, and the project-specific failure modes encountered on
FAU's TinyGPU cluster.

The repository currently contains reusable job scripts in `scripts/slurm/` and
the older Phase 2 entry point `scripts/phase2_hpc_single.sh`. Prefer adapting
those scripts for a single experiment over creating near-duplicates. This guide
does not define an experiment matrix or authorize production sweeps.

For copy-and-paste commands, see [HPC_COMMANDS.md](HPC_COMMANDS.md).

## Project HPC Overview

The expected workflow is:

1. Keep tracked code and configuration synchronized with Git.
2. Transfer ignored assets—datasets, checkpoints, split files, and selected
   results—explicitly.
3. Create and test the Python environment on TinyGPU.
4. Submit from the repository root with one GPU.
5. Monitor the allocation and logs.
6. Verify every expected artifact before downloading results.

TinyGPU uses Slurm. Commands issued on the shared `tinyx` frontend must target
the TinyGPU cluster. FAU provides wrappers such as `sbatch.tinygpu`,
`squeue.tinygpu`, `sinfo.tinygpu`, `salloc.tinygpu`, and `srun.tinygpu`. The
equivalent generic syntax is `--clusters=tinygpu`.

Never run training on the login node. Use it only for repository maintenance,
small file operations, submission, and monitoring.

## FAU TinyGPU Login

Access requires an active NHR@FAU account and registered SSH key. Authentication
procedures can change; confirm the current process in the official
[SSH documentation](https://doc.nhr.fau.de/access/ssh-command-line/) and verify
host keys against the official
[host-key list](https://doc.nhr.fau.de/access/ssh-hostkeys/).

The normal route is through the central SSH gateway:

```bash
ssh <USER>@csnhr.nhr.fau.de
ssh <USER>@tinyx.nhr.fau.de
```

For routine use, configure an SSH jump host in local `~/.ssh/config`:

```sshconfig
Host csnhr
    HostName csnhr.nhr.fau.de
    User <USER>
    IdentityFile ~/.ssh/id_ed25519_nhr_fau
    IdentitiesOnly yes

Host tinyx
    HostName tinyx.nhr.fau.de
    User <USER>
    ProxyJump csnhr
    IdentityFile ~/.ssh/id_ed25519_nhr_fau
    IdentitiesOnly yes
```

Then connect with:

```bash
ssh tinyx
```

Do not store private keys, passwords, or account names in this repository.

## Upload and Download

Use Git for source files whenever possible. The repository intentionally ignores
large or generated paths including `.venv/`, `data/processed/`, `runs/`,
`outputs/`, and `*.log`; Git therefore cannot transfer the runtime assets in
those paths.

FAU recommends the central access host for data transfer because the HPC file
systems are mounted there. From the local machine:

```bash
# Upload a file.
scp <LOCAL_FILE> <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/

# Upload a directory.
scp -r <LOCAL_DIRECTORY> \
  <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/<REMOTE_PARENT>/

# Download an experiment directory.
scp -r <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/runs/phase4/<RUN> \
  <LOCAL_DESTINATION>
```

Use `rsync` for large or resumable transfers:

```bash
rsync -avh --progress <LOCAL_DIRECTORY>/ \
  <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/<REMOTE_DIRECTORY>/
```

After a transfer, compare file counts and, for checkpoints or archives, a
checksum:

```bash
sha256sum <FILE>
```

Quote Windows paths containing spaces when running `scp` from PowerShell.

## Repository Structure on HPC

Place the checkout on a persistent project filesystem, normally `$WORK`, rather
than in `/var/tmp` or a job-local temporary directory:

```text
$WORK/<project>/Thesis-Mamba-for-CVD-using-ECG/
├── configs/
├── data/
│   └── processed/ecg_3_datasets/
├── docs/
├── logs/
├── results/
├── runs/
├── scripts/
│   └── slurm/
├── src/
├── tests/
└── .venv/
```

The prepared dataset manifest is expected at
`data/processed/ecg_3_datasets/manifest.csv`. Phase 4 additionally depends on
the configured source checkpoint and saved target-training subset files.

Keep durable checkpoints and results under the persistent repository path.
Treat `$TMPDIR` and `/var/tmp` as ephemeral.

## Python Environment

Create the environment on the HPC system; do not upload a local virtual
environment:

```bash
cd <REMOTE_REPO>
module purge
module load python
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The exact module name can vary. Inspect available modules with:

```bash
module avail python
module avail cuda
```

Install or validate GPU-dependent packages inside an interactive TinyGPU
allocation so that CUDA compatibility is tested on a compute node:

```bash
salloc.tinygpu --partition=work --gres=gpu:1 --time=01:00:00
source .venv/bin/activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
nvidia-smi
exit
```

Inside every batch job, log the Python executable, package versions, CUDA
availability, and `nvidia-smi` output. This makes environment drift diagnosable.

## SLURM Job Submission

Existing entry points are:

| Phase | Script |
|---|---|
| Phase 2 | `scripts/phase2_hpc_single.sh` |
| Phase 3 Mamba | `scripts/slurm/phase3_mamba_eval.slurm` |
| Phase 3 GRU | `scripts/slurm/phase3_gru_eval.slurm` |
| Phase 4 fine-tuning | `scripts/slurm/phase4_finetune.slurm` through `scripts/submit_phase4.sh` |

Before submission, change to the repository root and create the log directory.
Slurm opens stdout and stderr before the script body runs, so a job cannot
create its own missing parent log directory in time.

```bash
cd <REMOTE_REPO>
mkdir -p logs/phase4
bash scripts/submit_phase4.sh \
  --model mamba \
  --source ptbxl \
  --target cpsc2018 \
  --fraction 10 \
  --seed 42
```

See `docs/phase4_hpc_submission.md` for the parameter contract, checkpoint
registry, safety architecture, direct `sbatch` alternative, and examples for all
supported fractions. The helper also derives and passes the GPU GRES required by
the selected TinyGPU partition.

A maintainable project script should:

- request exactly one GPU;
- set an explicit partition and wall time;
- omit unsupported memory directives;
- write separate stdout and stderr files containing `%x` and `%j`;
- resolve the repository from `SLURM_SUBMIT_DIR`;
- activate `.venv`;
- fail on unset variables and command errors;
- validate inputs before starting Python; and
- validate required outputs before returning success.

Recommended shell prologue:

```bash
#!/usr/bin/env bash
#SBATCH --job-name=<NAME>
#SBATCH --partition=work
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --output=logs/<PHASE>/%x_%j.out
#SBATCH --error=logs/<PHASE>/%x_%j.err

set -euo pipefail
REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit this job from the repository root}"
cd "$REPO_ROOT"
source .venv/bin/activate
```

Do not add `#SBATCH --mem` on TinyGPU. Host CPU and memory resources are coupled
to the requested GPU type; an explicit memory request has caused submissions to
be rejected on this cluster.

## Queue Monitoring

```bash
# Cluster and partition availability.
sinfo.tinygpu

# Current user's queued and running jobs.
squeue.tinygpu -u "$USER"

# One job with useful fields.
squeue.tinygpu -j <JOB_ID> \
  -o "%.18i %.20j %.10P %.10T %.10M %.10l %.6D %R"

# Detailed scheduler record.
scontrol --clusters=tinygpu show job <JOB_ID>

# Cancel only the intended job.
scancel --clusters=tinygpu <JOB_ID>
```

Common live states include `PD` (pending), `R` (running), `CG` (completing), and
`CD` (completed). The reason column explains why a pending job is waiting.

## Log Inspection

```bash
tail -n 100 logs/<PHASE>/<JOB_NAME>_<JOB_ID>.out
tail -n 100 logs/<PHASE>/<JOB_NAME>_<JOB_ID>.err
tail -f logs/<PHASE>/<JOB_NAME>_<JOB_ID>.out
grep -Ei "error|exception|traceback|out of memory|nan" \
  logs/<PHASE>/<JOB_NAME>_<JOB_ID>.{out,err}
```

Stdout should identify the host, GPU, repository root, environment, resolved
configuration, input paths, output directory, and major training/evaluation
stages. A zero exit code is necessary but is not sufficient evidence of a valid
experiment; verify the artifacts as well.

## Completed-Job Status

Use accounting after the job leaves `squeue`:

```bash
sacct --clusters=tinygpu -j <JOB_ID> \
  --format=JobID,JobName,Partition,State,ExitCode,Elapsed,AllocTRES,MaxRSS
```

Inspect both the parent job and `.batch` step. `COMPLETED` with exit code `0:0`
is the expected scheduler outcome. `FAILED`, `OUT_OF_MEMORY`, `TIMEOUT`,
`CANCELLED`, or a nonzero exit code requires log inspection before resubmission.

## GPU Partitions

The current TinyGPU hardware policy is maintained in the official
[TinyGPU documentation](https://doc.nhr.fau.de/clusters/tinygpu/). Check it
before a large campaign because limits and availability may change.

| Partition | Typical GPU | GPU memory | Request | Intended project use |
|---|---:|---:|---|---|
| `work` | RTX 2080 Ti / RTX 3080 | 11 GB / 10 GB | `--partition=work --gres=gpu:1` | Default development, evaluation, and training that fits |
| `rtx3080` | RTX 3080 | 10 GB | `--partition=rtx3080 --gres=gpu:rtx3080:1` | Reproducibility tied to that GPU class |
| `a100` | A100 | 40 GB | `--partition=a100 --gres=gpu:a100:1` | Workloads proven not to fit smaller GPUs |
| `v100` | V100 | 32 GB | `--partition=v100 --gres=gpu:v100:1` | Compatibility or memory needs where appropriate |

The default maximum runtime for TinyGPU batch jobs is currently 24 hours.
Interactive allocations are intended for short diagnostics and currently have a
four-hour limit.

### When to Use A100

Use `work` first. Request `a100` only when:

- the model and minimum scientifically acceptable batch size cannot fit in
  10–11 GB;
- profiling demonstrates a material benefit that justifies the scarcer
  resource; or
- an experiment explicitly requires the same GPU architecture for
  reproducibility.

Do not switch partitions silently within a comparison. Record the GPU model,
CUDA/PyTorch versions, batch size, and job ID in the run metadata or log.

## Common Debugging Workflow

1. Record the job ID returned by `sbatch.tinygpu`.
2. Inspect `squeue.tinygpu -j <JOB_ID>` and its pending reason.
3. Read stderr first, then the final section of stdout.
4. Confirm `SLURM_SUBMIT_DIR`, `pwd`, `which python`, and `nvidia-smi` in the log.
5. Validate the configuration, checkpoint, manifest, and split paths with
   `test -f`.
6. Reproduce the failure in a short interactive allocation if needed.
7. Correct one cause at a time and submit one replacement job.
8. Preserve the failed job's logs; do not overwrite evidence.

### `--mem` Is Not Allowed

**Symptom:** submission is rejected because a memory option is not permitted.

**Cause:** TinyGPU allocates host resources with each GPU. An explicit
`#SBATCH --mem=...` conflicts with the cluster policy.

**Resolution:** remove the `--mem` directive from the submitted script. Choose
the GPU partition based on GPU-memory needs; do not attempt to work around the
policy with another Slurm memory flag.

### `REPO_ROOT` Becomes `/var/tmp`

**Symptom:** the job searches for `.venv`, configuration, or source files under
`/var/tmp` or a Slurm spool directory.

**Cause:** Slurm may execute a copied version of the script. Deriving the
repository from `BASH_SOURCE[0]` then resolves the spool copy rather than the
checked-out file.

**Resolution:** submit from the repository root and use:

```bash
REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "$REPO_ROOT"
```

Log both `SLURM_SUBMIT_DIR` and the resulting `pwd` before training.

### CUDA Out of Memory

**Symptom:** PyTorch reports `CUDA out of memory`, or the job is killed during a
specific training step.

**Resolution sequence:**

1. Confirm the allocated GPU and its memory with `nvidia-smi`.
2. Confirm only the intended training process is using the allocation.
3. Reduce the configured batch size.
4. Check that tensors, predictions, or graphs are not accumulated
   unintentionally.
5. Reproduce with a short run.
6. Use `a100` only if the minimum valid configuration still cannot fit on
   `work`.

Changing batch size can alter optimization behavior; record it as an experiment
configuration change.

### Missing Checkpoints

Checkpoints under ignored run/output directories are not transferred by Git.
Before submission:

```bash
test -f "<CHECKPOINT_PATH>" || {
  echo "Missing checkpoint: <CHECKPOINT_PATH>" >&2
  exit 1
}
```

Verify that the checkpoint belongs to the configured source dataset and model,
and prefer an absolute or repository-relative canonical path over a copied
one-off filename.

### Missing Split Files

Phase 4 label-efficiency runs depend on persisted nested target-training splits.
They must be transferred or deterministically generated before submission.

```bash
test -f "<SPLIT_DIRECTORY>/<FRACTION>_percent.csv" || exit 1
test -f "<SPLIT_DIRECTORY>/metadata.json" || exit 1
```

Confirm that the seed, target dataset, fraction, total training size, and subset
size in the metadata match the run configuration. Validation and test records
must never appear in a training subset.

## Best Practices

- Submit from a clean, recorded Git commit and log `git rev-parse HEAD`.
- Keep machine-specific paths in configuration or environment variables.
- Use one immutable output directory per model, transfer, fraction, and seed.
- Never overwrite a completed run or its logs.
- Store the resolved configuration with every experiment.
- Run explicit preflight checks for all non-generated inputs.
- Make shell scripts fail fast with `set -euo pipefail`.
- Use deterministic seeds and retain the saved subset CSV and metadata.
- Request the smallest sufficient GPU class and realistic wall time.
- Test a configuration with a short single job before any matrix submission.
- Download results only after checking file size, timestamps, and completion.
- Keep datasets and checkpoints out of Git; document their provenance.

## Pre-Submission Checklist

- [ ] The intended Git commit is present on HPC.
- [ ] Submission is being made from the repository root.
- [ ] `.venv` activates and imports PyTorch successfully.
- [ ] `torch.cuda.is_available()` was verified in a GPU allocation.
- [ ] The dataset manifest and processed signals exist.
- [ ] The source checkpoint exists and matches model/source dataset.
- [ ] The target subset CSV and `metadata.json` exist.
- [ ] Source, target, fraction, seed, and model agree across configuration and
      paths.
- [ ] Train, validation, and test splits are mutually exclusive.
- [ ] The target subset contains training records only.
- [ ] The output and log parent directories exist.
- [ ] Exactly one GPU is requested.
- [ ] The correct partition and wall time are set.
- [ ] No unsupported `#SBATCH --mem` directive remains.
- [ ] The script uses `SLURM_SUBMIT_DIR`, not its spool-file location.
- [ ] No job array or unintended sweep is enabled.
- [ ] Expected output files are listed for postflight verification.

## Post-Run Checklist

- [ ] `sacct` reports `COMPLETED` and exit code `0:0`.
- [ ] Stdout and stderr were inspected.
- [ ] Training history exists and is nonempty.
- [ ] The best checkpoint exists and is nonempty.
- [ ] Validation and complete test metrics exist.
- [ ] The resolved configuration and run metadata exist.
- [ ] The selected subset CSV and split metadata are preserved.
- [ ] The log records the GPU, wall time, best epoch, and output path.
- [ ] Results were downloaded and checked before remote cleanup.

## Official References

- [TinyGPU cluster](https://doc.nhr.fau.de/clusters/tinygpu/)
- [SSH command-line access](https://doc.nhr.fau.de/access/ssh-command-line/)
- [SSH and SCP basics](https://doc.nhr.fau.de/access/ssh-how-it-works/)
- [Copying data](https://doc.nhr.fau.de/data/copying/)
- [Slurm batch system](https://doc.nhr.fau.de/batch-processing/batch_system_slurm/)
- [Python environments](https://doc.nhr.fau.de/environment/python-env/)
- [PyTorch on NHR@FAU](https://doc.nhr.fau.de/apps/pytorch/)
