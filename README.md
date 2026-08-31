# Structured State Space Models for Cardiovascular Disease Classification using ECG Signals

## Overview

This repository supports a Master's thesis on multi-label classification of 12-lead electrocardiograms (ECGs) across heterogeneous clinical datasets. The central research question is whether Structured State Space Models, represented by Mamba, provide useful performance and transfer characteristics relative to established recurrent, convolutional, and transformer-based deep learning baselines.

The experimental programme studies three related settings:

- **in-domain performance**, where training and evaluation use partitions from the same dataset;
- **cross-dataset generalization**, where a source-trained checkpoint is evaluated zero-shot on another dataset; and
- **target-domain fine-tuning**, where a source-trained checkpoint is adapted using limited labelled data from the target training partition.

The repository contains data-manifest preparation, model implementations, training and evaluation pipelines, HPC orchestration, saved experiment metadata, and derived analyses. Reported results are descriptive for the recorded experimental conditions and should not be interpreted as clinical validation.

## Objectives

The project aims to:

1. build a consistent multi-label ECG classification pipeline across PTB-XL, CPSC2018, and Chapman–Shaoxing;
2. compare Mamba with RNN, GRU, LSTM, ResNet1D, and PatchTST baselines under a shared preprocessing and evaluation protocol;
3. select suitable GRU and Mamba architectures using validation performance;
4. quantify performance degradation under cross-dataset zero-shot transfer;
5. measure how target-domain performance changes as the amount of labelled target training data increases; and
6. preserve the configurations, checkpoints, splits, sample selections, metrics, and provenance needed to audit each experiment.

## Repository Structure

The following tree was generated from the current checkout. Local implementation details such as `.git/` and `.venv/` and the many individual generated files below `results/` and `runs/` are summarized rather than expanded.

```text
.
├── backups/                     # Archived Phase 3 result snapshots
├── configs/
│   ├── ecg_3_datasets.yaml      # Shared data, training, label, and model settings
│   ├── phase4_checkpoints.yaml  # Model/source checkpoint registry
│   └── phase4_finetune.yaml     # Experiment-neutral Phase 4 template
├── data/
│   ├── README.md                # Local dataset placement instructions
│   ├── metadata.csv             # Record metadata and unified labels (local/ignored)
│   ├── split_manifest.csv       # Dataset train/validation/test assignments (local/ignored)
│   ├── signals.tar              # Preprocessed NPZ signals (local/ignored)
│   └── processed/               # Generated model-ready manifest (local/ignored)
├── docs/                        # HPC and Phase 4 workflow documentation
├── notebooks/                   # Dataset exploration and visual analysis
├── results/
│   ├── architecture_search/     # Selected models, checkpoints, and search summaries
│   ├── phase2_final/            # Consolidated in-domain analyses
│   ├── phase3_cross_dataset/    # Canonical zero-shot metrics, tables, and figures
│   └── phase4_analysis/         # Fine-tuning summary, deltas, report, and figures
├── runs/
│   ├── phase2/                  # Per-dataset training outputs
│   └── phase4/                  # Fine-tuning runs and deterministic subset manifests
├── scripts/
│   ├── slurm/                   # Generic Slurm entry points
│   ├── run_phase2.py            # Phase 2 experiment launcher
│   ├── run_phase3_*_eval.py     # Phase 3 GRU and Mamba transfer evaluation
│   ├── run_phase4_finetune.py   # Phase 4 Python entry point
│   ├── submit_phase4.sh         # Parameterized Phase 4 submission helper
│   ├── phase4_hpc.py            # Phase 4 preflight/postflight validation
│   └── analyze_phase4_results.py # Reproducible Phase 4 analysis
├── src/
│   ├── datasets/                # Tar-backed unified ECG dataset loader
│   ├── models/                  # RNN, GRU, LSTM, ResNet1D, PatchTST, and Mamba
│   └── training/                # Training, metrics, architecture, and Phase 4 logic
├── tests/                        # Phase 4 pipeline and HPC validation tests
├── .gitignore
├── README.md
└── requirements.txt
```

`data/` and `runs/` contain scientific or reproducibility artifacts that are intentionally excluded from Git because of size or access constraints. Canonical thesis outputs under `results/` are versionable and should be reviewed for inclusion in milestone commits. None of these directories should be treated as a disposable build directory.

## Datasets

The experiments use a supervisor-provided, harmonized package derived from three public 12-lead ECG resources. The current split manifest contains 77,281 records: 21,799 PTB-XL, 10,330 CPSC2018/CPSC-Extra, and 45,152 Chapman–Shaoxing records. These are the counts in this repository's prepared corpus, not necessarily the headline counts of every upstream release.

| Dataset | Upstream source | Original ECG characteristics | Repository representation |
|---|---|---|---|
| **PTB-XL** | [PhysioNet PTB-XL](https://physionet.org/content/ptb-xl/1.0.0/) | Clinical 12-lead, 10-second ECGs distributed at 100 and 500 Hz | Preprocessed 100 Hz, `1000 × 12` NumPy arrays in compressed `.npz` members |
| **CPSC2018** | CPSC2018 and CPSC-Extra as distributed with the [PhysioNet/CinC Challenge 2020 data](https://physionet.org/content/challenge-2020/1.0.2/) | 12-lead recordings, originally 6–60 seconds at 500 Hz | Preprocessed 100 Hz, `1000 × 12` NumPy arrays in compressed `.npz` members |
| **Chapman–Shaoxing** | [PhysioNet large-scale 12-lead arrhythmia database](https://physionet.org/content/ecg-arrhythmia/1.0.0/) | 12-lead ECGs recorded at 500 Hz | Preprocessed 100 Hz, `1000 × 12` NumPy arrays in compressed `.npz` members |

The project reads each signal directly from `data/signals.tar`. The preparation script merges `metadata.csv` and `split_manifest.csv` one-to-one, validates split names and referenced tar members, and writes `data/processed/ecg_3_datasets/manifest.csv`. The loader accepts either channel orientation, center-crops longer inputs, zero-pads shorter inputs, applies per-lead z-score normalization, and returns tensors shaped `[12, 1000]`.

All datasets use the same ordered multi-label target space:

```text
NORM, MI, STTC, CD, HYP, OTHER
```

These labels represent normal ECG, myocardial infarction, ST/T changes, conduction disturbance, hypertrophy, and other diagnoses. The exact encoded columns are defined in `configs/ecg_3_datasets.yaml` and `src/datasets/ecg_3_datasets.py`.

## Experimental Pipeline

### Phase 1 — Dataset preparation

`scripts/prepare_ecg_3_datasets.py` constructs the model-ready manifest from the provided metadata and official split assignments while keeping the signal archive intact. `scripts/smoke_test_dataset.py` verifies that samples can be read from each split. Dataset exploration is recorded in `notebooks/ecg_3_datasets_analysis.ipynb`.

### Phase 2 — In-domain baselines and architecture optimization

Models are trained and evaluated separately on the PTB-XL, CPSC2018, and Chapman–Shaoxing partitions using `scripts/run_phase2.py` and `src/training/train.py`. Completed baseline runs cover:

- RNN
- GRU
- LSTM
- ResNet1D
- PatchTST
- Mamba

The training pipeline saves the resolved configuration, epoch histories, `last.pt`, the validation-selected `best.pt`, and test metrics. Architecture-search artifacts under `results/architecture_search/` document the GRU and Mamba configurations selected for subsequent transfer experiments. Checkpoints are selected by maximum validation Macro AUROC; the held-out test split is evaluated only after selection.

### Phase 3 — Cross-dataset zero-shot evaluation

Phase 3 evaluates source-trained GRU and Mamba checkpoints on all target datasets without updating model weights using target-domain data. Source architecture and weights are restored from the saved checkpoint, while the common input representation, label order, and fixed decision threshold are retained. The canonical per-transfer JSON files and aggregate analyses are stored in `results/phase3_cross_dataset/`.

The zero-shot protocol is therefore:

```text
source training and validation → source best.pt → target test evaluation
```

No target training or validation records are used to adapt a Phase 3 model.

### Phase 4 — Target-domain fine-tuning

Phase 4 starts from a registered source-domain GRU, Mamba, or ResNet1D checkpoint and fine-tunes all model parameters on a deterministic subset of the target dataset's **training** partition. Supported target fractions are 1%, 5%, 10%, 25%, and 100%. For a fixed transfer and seed, the subsets are prefixes of one seeded permutation and are therefore exactly nested.

Validation and test sets are never subsampled. Each run trains on the selected target subset, evaluates every epoch on the complete target validation split, selects `best.pt` by maximum validation Macro AUROC, and evaluates that checkpoint once on the complete target test split. The output directory records the selected sample IDs, resolved configuration, histories, checkpoints, final metrics, and submission metadata.

## HPC Workflow

Phase 4 uses one parameterized workflow rather than experiment-specific Slurm copies:

- `scripts/submit_phase4.sh` validates command-line parameters, derives the job name, log paths, GPU request, and scheduler options, then submits the generic job.
- `scripts/slurm/phase4_finetune.slurm` activates the Linux environment, resolves all paths from the experiment parameters, enforces overwrite and concurrency protection, runs preflight validation, starts training, and checks the required outputs.
- `scripts/phase4_hpc.py` resolves checkpoints, creates a per-run runtime configuration, creates or validates deterministic nested subsets, checks checkpoint compatibility, records SHA-256 provenance, and performs postflight consistency checks.
- `configs/phase4_checkpoints.yaml` is the checkpoint registry keyed by model and source dataset. `--checkpoint` can override the registry explicitly.
- `configs/phase4_finetune.yaml` is an experiment-neutral template. The resolved runtime file is saved as `submission_config.yaml` inside the run directory.

The submission helper maps TinyGPU partitions to their required GPU GRES automatically:

| Partition | GPU request |
|---|---|
| `work` | `gpu:1` |
| `a100` | `gpu:a100:1` |
| `v100` | `gpu:v100:1` |
| `rtx3080` | `gpu:rtx3080:1` |

Unknown partitions require an explicit `--gres` value, which keeps the helper portable without guessing cluster resources.

Example submission from the repository root:

```bash
bash scripts/submit_phase4.sh \
  --model mamba \
  --source ptbxl \
  --target cpsc2018 \
  --fraction 25 \
  --seed 42 \
  --partition a100
```

The preflight and postflight checks cover configuration identity, checkpoint existence and architecture compatibility, split integrity, subset sizes and IDs, metadata and hashes, required outputs, one-GPU visibility, and completed-output overwrite protection. Consult `docs/phase4_hpc_submission.md` and `docs/HPC_GUIDE.md` before submitting new jobs.

After confirming that Slurm reports `COMPLETED`, the output can be downloaded from the access host and verified locally:

```bash
scp -r <USER>@csnhr.nhr.fau.de:<REMOTE_REPO>/runs/phase4/<RUN> <LOCAL_DESTINATION>
sha256sum <DOWNLOADED_CHECKPOINT>
```

Use `rsync -avh --progress` instead of `scp` for large or resumable transfers. Preserve the complete seed directory rather than copying metrics alone.

## Current Results

Phases 1–3 are complete, and the PTB-XL → CPSC2018 Mamba Phase 4 sweep is complete for seed 42. The table below uses the canonical Phase 3 zero-shot result and saved Phase 4 test metrics. Values are rounded to three decimal places for readability.

| Target fraction | Training samples | Macro F1 | Macro AUROC | Macro AUPRC |
|---:|---:|---:|---:|---:|
| 0% (zero-shot) | 0 | 0.395 | 0.756 | 0.432 |
| 1% | 72 | 0.387 | 0.769 | 0.436 |
| 5% | 359 | 0.419 | 0.798 | 0.491 |
| 10% | 717 | 0.409 | 0.821 | 0.513 |
| 25% | 1,792 | 0.486 | 0.853 | 0.553 |
| 100% | 7,165 | 0.519 | 0.880 | 0.589 |

AUROC and AUPRC increase across this sweep, whereas Macro F1 is not monotonic. Because these results represent one model, one transfer direction, and one random seed, they do not by themselves establish statistical significance or generalization to other datasets, architectures, or clinical settings.

## Generated Analysis

The reproducible Phase 4 analysis is stored in `results/phase4_analysis/`:

- `summary.csv` — canonical zero-shot and fine-tuning metrics;
- `deltas.csv` — absolute and relative changes versus zero-shot and the preceding fraction;
- `report.md` — experiment verification, training-history analysis, results, discussion, and limitations;
- `fraction_vs_macro_f1.png`, `fraction_vs_macro_auroc.png`, and `fraction_vs_macro_auprc.png` — publication-quality adaptation curves; and
- `scripts/analyze_phase4_results.py` — analysis and cross-checking script.

Regenerate the derived analysis without rerunning training:

```bash
python scripts/analyze_phase4_results.py
```

## Reproducibility

To reproduce the repository workflow:

1. Clone the repository and record the Git commit used for the experiment.
2. Create a Python 3.12 environment and install `requirements.txt`.
3. Obtain the harmonized ECG package through the authorized project channel and place `metadata.csv`, `split_manifest.csv`, and `signals.tar` under `data/` as described in `data/README.md`.
4. Generate and verify the model-ready manifest:

   ```bash
   python scripts/prepare_ecg_3_datasets.py
   python scripts/smoke_test_dataset.py
   ```

5. Run the automated validation tests:

   ```bash
   python -m unittest discover -s tests -v
   ```

6. Reproduce in-domain runs with explicit datasets and models, for example:

   ```bash
   python scripts/run_phase2.py \
     --datasets ptbxl cpsc2018 chapman_shaoxing \
     --models rnn gru lstm resnet1d patchtst mamba
   ```

7. Preserve the selected Phase 2 checkpoints and run zero-shot transfer:

   ```bash
   python scripts/run_phase3_gru_eval.py
   python scripts/run_phase3_mamba_eval.py
   ```

8. Register the intended source checkpoint in `configs/phase4_checkpoints.yaml` and submit each Phase 4 fraction with `bash scripts/submit_phase4.sh`. Keep the model, source, target, seed, Git commit, configuration, and checkpoint fixed when constructing a label-efficiency curve.
9. Confirm every job's postflight checks and retain the entire output directory, including `submission_config.yaml`, `submission_metadata.json`, `selected_target_train_samples.csv`, histories, checkpoints, and `test_metrics.json`.
10. Run `python scripts/analyze_phase4_results.py` to reconstruct the summary, deltas, report, and figures from the saved results.

The dataset bundle is not distributed through Git. Exact numerical reproduction also depends on using the same data archive, split manifest, checkpoint bytes, random seed, software environment, and compatible CUDA/PyTorch runtime. SHA-256 values recorded in Phase 4 submission metadata should be compared when moving artifacts between systems.

## Requirements

The repository is currently developed and verified with **Python 3.12**. Create an isolated environment before installing dependencies.

PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Linux/HPC:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

GPU jobs require a CUDA-compatible PyTorch installation appropriate for the cluster driver. Follow the cluster's PyTorch guidance if its module or package index differs from the generic installation in `requirements.txt`.

## Citation

Please cite this work as:

```bibtex
@mastersthesis{sayad_2026_mamba_ecg,
  author = {Ibne Sayad},
  title  = {Structured State Space Models for Cardiovascular Disease Classification using ECG Signals},
  school = {Friedrich-Alexander-Universität Erlangen-Nürnberg},
  type   = {Forschungspraktikum in Computer Science},
  year   = {2026},
  note   = {Lehrstuhl für Mustererkennung (Informatik 5), Department Informatik. Advisor: Dr.-Ing. Tomás Arias Vergara. Project period: July--November 2026}
}
```

The original dataset publications and releases must also be cited according to their respective source pages.

## License

No repository-level license file is currently present. This documentation update does not change the project's licensing status. The ECG datasets remain subject to their respective upstream licenses, terms of use, and access conditions.
