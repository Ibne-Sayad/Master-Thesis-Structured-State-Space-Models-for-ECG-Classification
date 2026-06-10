# Dataset Files

Place the supervisor-provided ECG dataset files directly in this folder:

```text
data/
  metadata.csv
  split_manifest.csv
  signals.tar
```

The project reads ECG signals directly from `signals.tar`; the archive should not be extracted.

After placing the files, generate the processed manifest with:

```powershell
python scripts/prepare_ecg_3_datasets.py
```

This creates:

```text
data/processed/ecg_3_datasets/manifest.csv
```

Generated processed files are intentionally ignored by Git.

