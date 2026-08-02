# HPC Command Cheat Sheet

Compact command reference for this repository. Read
[HPC_GUIDE.md](HPC_GUIDE.md) before first use.

Replace angle-bracket placeholders before running commands.

## Login

```bash
ssh <USER>@csnhr.nhr.fau.de
ssh <USER>@tinyx.nhr.fau.de

# With the recommended local SSH config:
ssh tinyx
```

## Transfer

Run these from the local machine:

```bash
# Upload.
scp <LOCAL_FILE> <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/
scp -r <LOCAL_DIR> <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/<PARENT>/

# Download.
scp -r <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/runs/<RUN> <LOCAL_DEST>

# Resumable directory upload.
rsync -avh --progress <LOCAL_DIR>/ \
  <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/<REMOTE_DIR>/
```

## Repository and Environment

```bash
cd <REMOTE_REPO>
git status --short
git rev-parse HEAD

module purge
module load python
source .venv/bin/activate
which python
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Preflight

```bash
cd <REMOTE_REPO>
test -f requirements.txt
test -f data/processed/ecg_3_datasets/manifest.csv
test -f "<CHECKPOINT_PATH>"
test -f "<SPLIT_DIRECTORY>/10_percent.csv"
test -f "<SPLIT_DIRECTORY>/metadata.json"
mkdir -p logs/<PHASE>
```

## Interactive GPU Check

```bash
salloc.tinygpu --partition=work --gres=gpu:1 --time=01:00:00
cd <REMOTE_REPO>
source .venv/bin/activate
nvidia-smi
python -c "import torch; print(torch.cuda.get_device_name(0))"
exit
```

## Submit One Job

```bash
cd <REMOTE_REPO>

# Default work GPU.
sbatch.tinygpu --partition=work --gres=gpu:1 <JOB_SCRIPT>

# A100 only when justified.
sbatch.tinygpu --partition=a100 --gres=gpu:a100:1 <JOB_SCRIPT>
```

Do not use `--mem` on TinyGPU. Submit from the repository root and resolve it in
the script with:

```bash
REPO_ROOT="${SLURM_SUBMIT_DIR:?Submit from the repository root}"
cd "$REPO_ROOT"
```

## Monitor

```bash
sinfo.tinygpu
squeue.tinygpu -u "$USER"
squeue.tinygpu -j <JOB_ID> \
  -o "%.18i %.20j %.10P %.10T %.10M %.10l %.6D %R"
scontrol --clusters=tinygpu show job <JOB_ID>
```

## Logs

```bash
tail -n 100 logs/<PHASE>/<JOB_NAME>_<JOB_ID>.out
tail -n 100 logs/<PHASE>/<JOB_NAME>_<JOB_ID>.err
tail -f logs/<PHASE>/<JOB_NAME>_<JOB_ID>.out
grep -Ei "error|exception|traceback|out of memory|nan" \
  logs/<PHASE>/<JOB_NAME>_<JOB_ID>.{out,err}
```

## Completed Job

```bash
sacct --clusters=tinygpu -j <JOB_ID> \
  --format=JobID,JobName,Partition,State,ExitCode,Elapsed,AllocTRES,MaxRSS
```

Expected parent-job state: `COMPLETED`, exit code `0:0`.

## Cancel

```bash
scancel --clusters=tinygpu <JOB_ID>
```

Verify the job ID before cancelling.
