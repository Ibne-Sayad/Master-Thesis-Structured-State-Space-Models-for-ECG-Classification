# Master Thesis: Structured State Space Models for ECG Classification

This project contains the data preparation and analysis foundation for ECG classification experiments using structured state space models.

## Dataset

The current experiment uses the supervisor-provided ECG 3 Datasets package:

- `metadata.csv`: labels and metadata for each ECG record
- `split_manifest.csv`: official train/validation/test partitions
- `signals.tar`: ECG signals stored as `.npz` files

The ECG signals are read directly from `signals.tar` without extracting the archive.

Expected local layout:

```text
data/
  metadata.csv
  split_manifest.csv
  signals.tar
```

Large dataset files and generated processed outputs are ignored by Git.

## Setup

Install dependencies:

```powershell
pip install -r requirements.txt
```

## Prepare Manifest

Create the model-ready manifest from the metadata and official split file:

```powershell
python scripts/prepare_ecg_3_datasets.py
```

The script writes:

```text
data/processed/ecg_3_datasets/manifest.csv
```

The manifest keeps references to tar members, for example:

```text
preprocessed/chapman_shaoxing__id-JS00001__name-JS00001.npz
```

## Dataset Loader

The dataset loader is implemented in:

```text
src/datasets/ecg_3_datasets.py
```

It loads each `.npz` signal directly from `signals.tar` using Python's tarfile support and returns:

- ECG signal tensor shaped `[channels, time]`
- multi-hot diagnostic superclass target
- sampling frequency
- record metadata

## Analysis Notebook

Dataset representation and exploratory analysis live in:

```text
notebooks/ecg_3_datasets_analysis.ipynb
```

The notebook includes:

- dataset statistics
- source dataset distribution
- official split distribution
- diagnostic class distribution
- demographic summaries
- tar-based signal checks
- example 12-lead ECG plot

