# Phase 4 Fine-tuning Infrastructure

## Scope

This infrastructure runs one label-efficient cross-dataset fine-tuning experiment.
It loads a source-domain GRU, Mamba, or ResNet1D checkpoint, selects a deterministic random
subset of the target training split, fine-tunes all model parameters, validates on
the full target validation split, and evaluates the validation-selected checkpoint
on the full target test split.

HPC submission automation is provided separately by
`scripts/slurm/phase4_finetune.slurm`, `scripts/submit_phase4.sh`, and
`scripts/phase4_hpc.py`. The training pipeline itself still does not implement
scratch training, parameter freezing, separate learning rates, class balancing,
plotting, or statistical analysis.

## Newly added files

- `src/training/phase4.py`: Phase 4 configuration validation, checkpoint loading,
  subset selection and persistence, output naming, and the single-run training flow.
- `scripts/run_phase4_finetune.py`: thin command-line entry point.
- `configs/phase4_finetune.yaml`: editable configuration for one experiment.
- `configs/phase4_checkpoints.yaml`: central default checkpoint registry used by
  generic HPC submissions.
- `scripts/slurm/phase4_finetune.slurm`: the only Phase 4 Slurm job script.
- `scripts/submit_phase4.sh`: derives scheduler-level job and log settings.
- `scripts/phase4_hpc.py`: runtime configuration, split, checkpoint, provenance,
  and postflight validation.
- `tests/test_phase4.py`: lightweight tests for deterministic sampling, output
  naming, checkpoint compatibility, and architecture restoration.

No Phase 2 or Phase 3 source file is modified.

## Execution flow

1. Load `configs/phase4_finetune.yaml` and its `base_config`.
2. Require `mode: finetune` and restrict the model to `gru`, `mamba`, or `resnet1d`.
3. Load the pretrained checkpoint on CPU.
4. Recover the selected model architecture from the checkpoint's stored config.
   Current data and training settings still come from the configured base file.
5. Construct only the target dataset's `train` split and generate one seeded
   permutation of all filtered training indices.
6. Create the 1%, 5%, 10%, 25%, and 100% subsets as ordered prefixes of that
   permutation, using `ceil(train_size * fraction / 100)`.
7. Save all five reusable subset CSVs under
   `runs/phase4/splits/<source>_to_<target>/seed_<seed>/`, together with
   `metadata.json`. Also save the selected experiment subset as
   `selected_target_train_samples.csv` in the experiment directory.
8. Restore model weights strictly. Optimizer state is not loaded; a new AdamW
   optimizer is created from the existing training configuration.
9. Fine-tune on the selected target-train subset, validate on the complete target
   validation split, and select `best.pt` by validation Macro AUROC, matching the
   existing trainer.
10. Evaluate `best.pt` on the complete target test split and write unchanged loss,
   Macro F1, Micro F1, Macro AUROC, and Macro AUPRC metrics.

## Launching one experiment

For a direct non-Slurm run, populate every blank experiment value in the
`phase4` block of `configs/phase4_finetune.yaml`, then run:

```powershell
python scripts/run_phase4_finetune.py --config configs/phase4_finetune.yaml --mode finetune
```

The checked-in file is intentionally an experiment-neutral template. Generic HPC
submission creates a resolved per-run copy without editing the template. Running
the direct command starts training only after all required values have been set.

The output layout is:

```text
runs/phase4/
  splits/
    ptbxl_to_cpsc2018/
      seed_42/
        1_percent.csv
        5_percent.csv
        10_percent.csv
        25_percent.csv
        100_percent.csv
        metadata.json
  ptbxl_to_cpsc2018/
    mamba/
      frac_10/
        seed_42/
          config_used.yaml
          selected_target_train_samples.csv
          history.json
          history.csv
          train_history.csv
          best.pt
          last.pt
          test_metrics.json
```

Set `model` to `gru`, `mamba`, or `resnet1d` and provide the matching source
checkpoint. Checkpoint model metadata is checked when present, so a checkpoint
from one supported model family cannot silently initialize another.

## Assumptions and design decisions

- `target_fraction` must be one of `1`, `5`, `10`, `25`, or `100`, representing
  1%, 5%, 10%, 25%, or 100%.
- Fractions are rounded upward so a non-empty training dataset always contributes
  at least one sample.
- Sampling occurs only after constructing the target `train` split. Validation and
  test datasets are created independently and are never candidates for sampling.
- One NumPy-seeded permutation is shared by every fraction. Each subset is an
  ordered prefix, so smaller fractions are exactly nested in larger fractions.
- Sampling remains random without class balancing or stratification.
- The selected CSV records the index within the filtered target training dataset,
  `record_id`, `patient_id`, dataset, and tar member.
- Reusable split CSVs record `record_id`, `patient_id`, filtered dataset index, and
  the multi-label vector. Their transfer-pair directory prevents different target
  datasets from overwriting one another when they use the same seed.
- The same seed initializes sampling, Python, NumPy, PyTorch, CUDA, and the shuffled
  training DataLoader. Exact GPU reproducibility still depends on deterministic
  support for the installed PyTorch/CUDA operations.
- Existing checkpoints using `model`, `model_state_dict`, or `state_dict` weight
  keys are accepted. Raw state dictionaries and `module.`-prefixed DataParallel
  weights are also accepted.
- Weight restoration is strict because Phase 4 does not change the architecture or
  classification head. A mismatch fails early instead of partially loading weights.
- The optimizer is intentionally new. No source optimizer or scheduler state is
  restored.
- The base configuration's existing learning rate, epoch count, batch size,
  threshold, metrics, and device settings are reused.

## Future extension points

Future work can add explicit fine-tuning strategies (head-only or frozen backbone),
a scratch baseline, alternative learning rates, multi-seed orchestration, and
result aggregation around this single-run foundation.

Do not add per-experiment Slurm files. Submit every model, transfer, fraction, and
seed through the generic workflow documented in
`docs/phase4_hpc_submission.md`.
