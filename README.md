# Structured State Space Models for Cardiovascular Disease Classification using ECG Signals

Experimental code and evidence for the FAU master's thesis by Ibne Sayad, supervised by Dr.-Ing. Tomás Arias Vergara.

## Purpose and scope

This project compares recurrent, convolutional, transformer, and selective state-space models for multilabel classification of 12-lead ECGs. It studies in-domain classification, cross-dataset generalization, and adaptation with limited target-training data. Results are descriptive under the recorded experimental conditions; they do not establish clinical validity or statistical equivalence between architectures.

**Two reproduction tasks are different:**

1. **Reconstruct saved results:** read the original JSON artifacts and rebuild tables/figures. This does not train or evaluate models. The submission validation compares nine existing CSVs against 98 original JSON artifacts.
2. **Retrain or reevaluate:** execute models using datasets, checkpoints, an appropriate environment, and the recorded protocol. Historical seeds, upstream dataset preparation, and original environments are partly unavailable. Exact numerical reproduction is not claimed.

See [submission instructions and limitations](docs/SUBMISSION.md) and [review of newly included assets](docs/SUBMISSION_SOURCE_REVIEW.md).

## Experiments and preserved evidence

| Experiment family | Recorded coverage | Canonical evidence |
|---|---|---|
| Phase 2 original baselines | RNN, LSTM, GRU, ResNet1D, PatchTST, Mamba on all three datasets: 18 runs | `runs/phase2/<dataset>/<model>/` |
| GRU/Mamba architecture selection | 10 PTB-XL candidates and four selected-model runs on the other datasets | `results/architecture_search/` |
| Phase 3 zero-shot | GRU/Mamba: six external directions each, plus same-domain checks | `results/phase3_cross_dataset/{gru,mamba}/` |
| Phase 4 fine-tuning | GRU/Mamba: six directions each at 10% and 100%, seed 42 | `runs/phase4/` |
| Additional data efficiency | GRU/Mamba PTB-XL to CPSC2018 at 1%, 5%, 25%; complements 10%/100% | `runs/phase4/ptbxl_to_cpsc2018/` |
| Phase 4.1 ResNet1D extension | Six zero-shot directions; six directions at 10% and 100% fine-tuning | `runs/Phase 4.1/{phase3_zero_shot/resnet1d,resnet1d_phase4}/` |
| Phase 4.1 hybrids | GRU→Mamba, Mamba→GRU, ResNet1D→Mamba, Mamba→ResNet1D on all three datasets: 12 runs | `runs/Phase 4.1/hybrids/` |
| Frozen TiRex | Three source-trained linear heads; six external transfers; frozen features | `runs/Phase 4.1/tirex/` |
| Class balancing | Weighted-sampling PTB-XL GRU, seed 42 | `runs/Phase 4.1/balanced_class/ptbxl/gru/` |

An additional PTB-XL Autoformer result exists in the historical master table. It is preserved but is outside the six core standalone baselines. Pilot/smoke runs and the existence of a launcher do not establish additional completed experiments. The Mamba implementation is the repository's **Mamba-style selective SSM** in `src/models/mamba.py`; no external `mamba_ssm` package is required.

## Repository structure

```text
configs/           Shared model/data settings, checkpoint registry, batch templates
src/datasets/      Tar-backed dataset loader
src/models/        Standalone models, hybrids, frozen TiRex wrapper
src/training/      Training, fine-tuning, metrics, frozen-feature/head workflow
scripts/           Launchers, analyses, figure generators, submission packager
scripts/slurm/     Linux/Slurm wrappers
runs/              Original run evidence, mostly outside Git
results/           Architecture search and historical/derived analyses
thesis_results/    Traceable CSV/LaTeX tables and figure outputs/generators
docs/              Workflow documentation and dated audit evidence
notebooks/         Dataset exploration
submission/        Generated inventories, validation, and ignored selective archives
data/              Authorized harmonized dataset bundle, outside Git
```

Preserve `runs/Phase 4.1/` including its space and capitalization. Historical audit documents describe their inspection dates and do not supersede the current submission manifest.

## Datasets and input representation

The experiments use a supervisor-provided harmonized package derived from PTB-XL, CPSC2018/CPSC-Extra, and the large-scale Chapman-Shaoxing-labelled arrhythmia corpus. The prepared corpus contains 77,281 records: 21,799 PTB-XL, 10,330 CPSC, and 45,152 Chapman-labelled records. These are package counts, not independently verified original-release patient counts.

Obtain the authorized package separately; cloning Git does not provide the signals:

```text
data/metadata.csv
data/split_manifest.csv
data/signals.tar
data/processed/ecg_3_datasets/manifest.csv
```

`data/README.md` describes placement. If the prepared manifest is unavailable, create it with `scripts/prepare_ecg_3_datasets.py`. That script joins supplied labels and split assignments; it does not reconstruct upstream harmonization or generate the original splits. Do not regenerate an existing submitted manifest in place.

The loader reads NPZ members directly from the tar archive. Archived signals are sampled at 100 Hz with 12 channels; CPSC recordings can exceed 1,000 samples. The loader center-crops or right-pads to 1,000 samples, then applies per-record/per-lead z-score normalization. Models receive `[batch, 12, 1000]`. Targets are multilabel, ordered:

```text
NORM, MI, STTC, CD, HYP, OTHER
```

The supplied original-to-six diagnosis mapping, OTHER/all-zero-label semantics, resampling/filter settings, and split-generation protocol are not fully available. Stored patient IDs are record-derived: record-disjoint assignments do **not** establish person-disjoint splits. See `docs/chapter4_evidence_report.md` for evidence and limitations. One original ECG recording preserved for illustration does not resolve corpus-wide provenance.

## Environment setup

Python 3.12 is the project baseline. The requirements are compatibility specifications, not a recovered historical environment lock.

PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For the ECG illustration, install `requirements-figures.txt`, which adds WFDB. For TiRex, use a separate environment and install both `requirements.txt` and `requirements-tirex.txt`. The latter pins the optional TiRex package, but the historical pretrained backbone revision remains unknown. A future fresh extraction should use an explicitly chosen revision/local model path; it must not be represented as the recovered historical revision.

GPU execution requires a compatible PyTorch/CUDA/driver combination. `submission/environment_observed.json` records the environment used to validate the submission, **not** the historical HPC environment. CPU-only saved-result reconstruction does not require CUDA or TiRex extraction.

## Reconstruct tables and figures from saved evidence

First restore the selective evidence package into a **new working copy** as described in `docs/SUBMISSION.md`. Do not extract over originals. Source scripts expect the canonical paths above, including the evidence under `runs/` that is absent from Git alone.

Validate saved scientific inputs without modifying them (writes package validation records):

```bash
python -B scripts/prepare_submission.py verify --originals
```

This checks an existing package; it does not regenerate scientific outputs. On a receiver with only the selected archives, use `verify` without `--originals`; the signal archive and resume-only checkpoints are separate transfers.

To rebuild derived tables and figures, use a disposable reproduction copy: the following commands **write derived outputs** at their normal paths and should not run on the preserved submission originals.

```bash
python scripts/build_thesis_results.py
python scripts/plot_thesis_results.py
```

The first reads original test JSONs, links them by experiment identity, and produces the nine CSV tables in `thesis_results/tables/`. The second uses those saved tables for general thesis figures. Chapter-specific figures additionally use:

```bash
python scripts/plot_chapter5_average_macrof1_transfer_summary.py
python scripts/plot_chapter5_data_efficiency.py
python scripts/plot_chapter5_finetuning_comparison.py
python scripts/plot_chapter5_hybrid_comparison.py
python scripts/plot_chapter5_three_panel_comparison.py
```

The three `plot_chapter5_*three_regimes_cpsc.py` scripts and `scripts/plot_chapter5_mamba_vs_resnet_three_regimes_cpsc.py` provide supplementary views. The architecture-validation generator is `scripts/plot_verified_architecture_validation.py`; it deliberately refuses existing outputs, so use a fresh destination checkout rather than deleting submission figures. Inspect its output constants first.

Meeting discussion figures are separately labelled in `thesis_results/experimental_results_analysis/`; their generator and validation JSON are preserved. The ECG generator is `thesis_results/figures/ecg_waveform/generate_annotated_ecg.py` and requires its `source/` files from the evidence archive. Its Q annotation is a documented manual illustrative assignment, not independently validated wave delineation. The last PNG-only text adjustment intentionally left the PDF unchanged; both original exports are preserved without silently revising either.

Earlier analyses are available through `scripts/analyze_phase3_cross_dataset.py`, `scripts/analyze_phase4_results.py`, and `scripts/analyze_phase4_complete.py`. These regenerate their own historical analysis directories and are not the master table builder. Never mix default baseline metrics, tuned architectures, validation scores, or tuned-threshold evaluations when reconstructing a thesis comparison.

## Rerunning experiments: supported commands, not exact historical reconstruction

Use new output directories. Do not overwrite submission runs or relabel new runs as the historical experiments. Recoverable historical budgets and their limitations are listed in `docs/SUBMISSION.md`.

Example baseline rerun with an explicitly stated 10-epoch budget:

```bash
python scripts/run_phase2.py --datasets ptbxl cpsc2018 chapman_shaoxing --models rnn lstm gru resnet1d patchtst mamba --epochs 10 --output-root runs/reproduction_phase2
```

The existing baseline/hybrid trainer has no explicit seed argument or initialization protocol; this command does not recreate a known historical random seed. No training algorithm was changed for submission preparation.

Example hybrid rerun:

```bash
python src/training/train.py --dataset ptbxl --model gru_mamba --epochs 20 --output-dir runs/reproduction_hybrids/ptbxl/gru_mamba
```

GRU/Mamba zero-shot launchers restore their registered selected source checkpoints. Write new results:

```bash
python scripts/run_phase3_gru_eval.py --output-dir results/reproduction_phase3/gru --summary results/reproduction_phase3/gru_summary.csv
python scripts/run_phase3_mamba_eval.py --output-dir results/reproduction_phase3/mamba --summary results/reproduction_phase3/mamba_summary.csv
```

`scripts/run_phase3_extension_eval.py` exposes a 30-task plan; indices 0-5 are the ResNet1D directions. The remaining hybrid transfer tasks are supported experiments, not claimed completed thesis results. Use a new output root when executing tasks.

Phase 4 supports a populated experiment configuration through `scripts/run_phase4_finetune.py` and the registry in `configs/phase4_checkpoints.yaml`. `configs/phase4_finetune.yaml` is an empty template, not a directly executable experiment. Populate a new configuration/output root using the documented workflow; historical absolute HPC paths may need explicit local mapping in the new configuration. Preserve historical configurations unchanged.

TiRex extraction/head commands support `--output-root` for a separate rerun. `scripts/extract_tirex_embeddings.py` also accepts `--revision`, `--model-path`, and `--cache-dir`. The historical package uses `runs/Phase 4.1/tirex/`, while the default YAML uses `runs/tirex_zero_shot_classification/`. The balancing script is `scripts/run_balanced_class_experiment.py` with `configs/balanced_class_ptbxl_gru.yaml`; its default output is `runs/balanced_class/ptbxl/gru`, while preserved evidence is under `runs/Phase 4.1/`. Document any new configuration and output mapping.

## Training, evaluation, and interpretation

Training uses BCEWithLogitsLoss and validation Macro-AUROC checkpoint selection. Evaluation applies sigmoid and a 0.5 threshold for F1. Macro-F1 includes all configured classes with `zero_division=0`. Macro-AUROC averages classes with positives and negatives; Macro-AUPRC is mean scikit-learn average precision over classes with at least one positive. These definitions are implemented in `src/training/metrics.py`.

Phase 4 fine-tunes all parameters from source checkpoints on nested target-training subsets, seed 42; validation and test partitions remain full and fixed. The six-direction averages are descriptive, not repeated-seed statistical estimates. Different training budgets and unrecorded initialization prevent attributing every baseline/hybrid/balancing difference solely to architecture or sampling.

## HPC / Slurm

Slurm wrappers require Linux, scheduler commands, appropriate partitions/GRES, allocated resources, and `.venv/bin/activate`; TiRex wrappers optionally use `.venv-tirex/`. These are FAU/NHR-oriented wrappers, not prerequisites for rebuilding saved tables on a laptop. Configure modules/CUDA according to the actual host.

Read `docs/HPC_GUIDE.md`, `docs/phase4_hpc_submission.md`, and `docs/phase4_finetuning_infrastructure.md` before submitting. `scripts/submit_phase4.sh`, `scripts/slurm/phase4_finetune.slurm`, and `scripts/phase4_hpc.py` provide parameter checks, source restoration, subset records, overwrite protection, and preflight/postflight provenance. Existing completed directories must remain protected. No HPC jobs are launched by submission packaging.

The test suite is `python -m unittest discover -s tests -v`; run it in a disposable working copy if filesystem effects are a concern. Submission validation uses syntax checks, safe imports, and pure result builders without running training or the full suite.

## Submission artifacts and integrity

```bash
python -B scripts/prepare_submission.py build
python -B scripts/prepare_submission.py verify --originals
```

`build` refuses an existing `submission/` directory. It selectively packages original evidence, preserves relative paths, and never writes to `data/`, `runs/`, `results/`, historical logs, or existing thesis outputs. It creates an ignored small evidence archive and a separate large archive of scientific best checkpoints, TiRex chunks, and preserved representation arrays. `last.pt` files and `data/signals.tar` are indexed and hashed but are not duplicated into those archives. See `docs/SUBMISSION.md` for transfer and verification instructions.

## Citation and licensing

```bibtex
@mastersthesis{sayad_2026_mamba_ecg,
  author = {Ibne Sayad},
  title = {Structured State Space Models for Cardiovascular Disease Classification using ECG Signals},
  school = {Friedrich-Alexander-Universität Erlangen-Nürnberg},
  type = {Master's thesis},
  year = {2026},
  note = {Lehrstuhl für Mustererkennung (Informatik 5). Advisor: Dr.-Ing. Tomás Arias Vergara}
}
```

Cite the original dataset/model releases as appropriate. No repository-wide license is asserted by this submission preparation. Dataset metadata/signals and TiRex weights remain subject to their original terms. Transfer restricted evidence through the authorized thesis submission channel rather than publishing it automatically.
