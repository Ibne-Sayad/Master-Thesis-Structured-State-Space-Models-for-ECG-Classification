# Phase 4 Generic HPC Submission

## Architecture

Every Phase 4 experiment is submitted through one scheduler script:

```text
scripts/submit_phase4.sh
        |
        | derives the Slurm job name, scheduler options, and log paths
        v
scripts/slurm/phase4_finetune.slurm
        |
        | resolves the checkpoint and every run-specific path
        | creates and validates a per-run configuration
        | validates deterministic split artifacts under a filesystem lock
        v
scripts/phase4_hpc.py
        |
        v
scripts/run_phase4_finetune.py
```

The existing Python training entry point remains unchanged. The generic job writes
`submission_config.yaml` and passes it to the same
`scripts/run_phase4_finetune.py --mode finetune` command used previously.

Default source checkpoints are centralized in
`configs/phase4_checkpoints.yaml`. An individual submission can override the
registered checkpoint with `--checkpoint`.

## Required variables

| Submission option | Slurm environment variable | Meaning |
|---|---|---|
| `--model` | `MODEL` | `gru`, `mamba`, or `resnet1d` |
| `--source` | `SOURCE_DATASET` | Source/pretraining dataset |
| `--target` | `TARGET_DATASET` | Target/fine-tuning dataset |
| `--fraction` | `TARGET_FRACTION` | Target training percentage: 1, 5, 10, 25, or 100 |
| `--seed` | `SEED` | Non-negative subset/training seed |

Optional settings:

| Option | Default | Purpose |
|---|---|---|
| `--partition` | `work` | TinyGPU partition |
| `--gres` | Derived from `--partition` | Explicit GPU GRES override for another cluster or partition |
| `--time` | `12:00:00` | Slurm wall-time limit |
| `--checkpoint` | Checkpoint registry | Explicit source checkpoint override |
| `--config-template` | `configs/phase4_finetune.yaml` | Phase 4 template and base-config reference |
| `--checkpoint-registry` | `configs/phase4_checkpoints.yaml` | Default checkpoint mapping |

`TIME_LIMIT`, `PARTITION`, `GPU_GRES`, `CHECKPOINT`, `CONFIG_TEMPLATE`, and
`CHECKPOINT_REGISTRY` can also be supplied as environment variables.

The helper derives the TinyGPU GPU request automatically:

| Partition | Derived GRES |
|---|---|
| `work` | `gpu:1` |
| `a100` | `gpu:a100:1` |
| `v100` | `gpu:v100:1` |
| `rtx3080` | `gpu:rtx3080:1` |

For an unrecognized partition, submission stops instead of guessing. Supply
`--gres <value>` (or `GPU_GRES`) to use the framework on another partition or
cluster without editing the generic Slurm script.

## Recommended submission command

Submit from the repository root:

```bash
mkdir -p logs/phase4

bash scripts/submit_phase4.sh \
  --model mamba \
  --source ptbxl \
  --target cpsc2018 \
  --fraction 1 \
  --seed 42
```

The helper is recommended because Slurm processes job name, partition, GRES,
wall time, stdout, and stderr paths before the job script starts. The helper
derives those scheduler-level values and supplies them to `sbatch.tinygpu`; the
generic Slurm script cannot safely change them after startup.

The equivalent direct command is:

```bash
mkdir -p logs/phase4

sbatch.tinygpu \
  --job-name=p4_mamba_ptbxl_to_cpsc2018_f1_s42 \
  --partition=work \
  --gres=gpu:1 \
  --time=12:00:00 \
  --output=logs/phase4/p4_mamba_ptbxl_to_cpsc2018_f1_s42_%j.out \
  --error=logs/phase4/p4_mamba_ptbxl_to_cpsc2018_f1_s42_%j.err \
  --export=ALL,MODEL=mamba,SOURCE_DATASET=ptbxl,TARGET_DATASET=cpsc2018,TARGET_FRACTION=1,SEED=42,PARTITION=work,GPU_GRES=gpu:1,TIME_LIMIT=12:00:00 \
  scripts/slurm/phase4_finetune.slurm
```

Use the helper for routine work so these repeated scheduler arguments cannot
diverge.

## Fraction examples

### 1%

```bash
bash scripts/submit_phase4.sh --model mamba --source ptbxl --target cpsc2018 --fraction 1 --seed 42
```

### 5%

```bash
bash scripts/submit_phase4.sh --model mamba --source ptbxl --target cpsc2018 --fraction 5 --seed 42
```

### 10%

```bash
bash scripts/submit_phase4.sh --model mamba --source ptbxl --target cpsc2018 --fraction 10 --seed 42
```

### 25%

```bash
bash scripts/submit_phase4.sh --model mamba --source ptbxl --target cpsc2018 --fraction 25 --seed 42
```

### 100%

```bash
bash scripts/submit_phase4.sh --model mamba --source ptbxl --target cpsc2018 --fraction 100 --seed 42
```

For GRU or ResNet1D, change only `--model gru` or `--model resnet1d`. For a new transfer direction, change
`--source` and `--target`. For repeated runs, change `--seed`.

## Automatically derived paths

For inputs `<source>`, `<target>`, `<model>`, `<fraction>`, and `<seed>`, the
framework derives:

```text
Job name:
  p4_<model>_<source>_to_<target>_f<fraction>_s<seed>

Logs:
  logs/phase4/<job-name>_<job-id>.out
  logs/phase4/<job-name>_<job-id>.err

Shared deterministic splits:
  <output-root>/splits/<source>_to_<target>/seed_<seed>/

Experiment output:
  <output-root>/<source>_to_<target>/<model>/frac_<fraction>/seed_<seed>/

Runtime configuration:
  <experiment-output>/submission_config.yaml

Provenance:
  <experiment-output>/submission_metadata.json
```

The output root is read from the template configuration rather than duplicated
in the Slurm script.

## Safety and reproducibility checks

Before training, the job:

1. Validates all identifiers, the allowed fraction, and the seed.
2. Resolves the checkpoint from the central registry or explicit override.
3. Rejects a run when `test_metrics.json` already exists.
4. Acquires a non-blocking per-output lock to prevent duplicate jobs from writing
   the same run.
5. Acquires a transfer/seed split lock so concurrent fractions cannot race while
   creating split files.
6. Creates a resolved per-run YAML configuration and checks every value against
   the submitted parameters.
7. Strictly loads the checkpoint into the requested architecture before GPU
   training starts.
8. Creates or reuses all canonical nested subset CSVs.
9. Validates every subset size, unique/range-valid dataset indices, record IDs,
   patient IDs, and fraction-neutral split metadata.
10. Confirms the selected subset comes from the target training partition.
11. Records checkpoint, template, runtime-config, manifest, and selected-split
    SHA-256 hashes.
12. Records the target test-set size and a sorted test-record-ID SHA-256 hash.
13. Records the job ID/name, partition, requested time, hostname, Git commit,
    timestamps, paths, model, transfer, fraction, and seed.
14. Requires exactly one visible CUDA GPU.

After training, it verifies all expected files, confirms that `best.pt` is the
maximum-validation-Macro-AUROC checkpoint, checks result identity fields and
selected-sample counts, and changes `submission_metadata.json` from `prepared`
to `completed`.

## Shared split metadata

All fractions for one transfer and seed use the same seeded master permutation
and the same split directory. Therefore, `metadata.json` is deliberately
fraction-neutral. It records:

- source and target datasets;
- seed;
- complete target-training count;
- split name; and
- the canonical size for every available fraction.

The requested experiment fraction remains recorded in the runtime configuration,
selected-sample CSV, result JSON, and submission metadata. This prevents
concurrent fractions from overwriting shared metadata with contradictory
experiment-specific values.

## Adding experiments

Do not add another `.slurm` file.

- New fraction or seed: submit the generic script with different parameters.
- New transfer direction using an existing model: add the source checkpoint to
  `configs/phase4_checkpoints.yaml` if it is not already registered, then submit.
- One-off checkpoint: use `--checkpoint /path/to/best.pt`; do not edit the
  registry for a temporary test.
- New supported model family: first add and test it in the Python Phase 4
  pipeline, then add its source checkpoints to the registry. The scheduler
  framework itself should remain unchanged.
- Scheduler resource change: pass `--partition` and `--time`; do not copy the
  Slurm script.

## Why this prevents copy-paste failures

There is one source of truth for each submitted value. Paths, job names,
metadata expectations, and output validation all derive from the same five
parameters. A changed fraction cannot leave an old output directory or metadata
constant behind, and a changed source/model automatically selects the matching
registered checkpoint. Locks and overwrite checks also make accidental duplicate
submissions fail safely instead of corrupting results.
