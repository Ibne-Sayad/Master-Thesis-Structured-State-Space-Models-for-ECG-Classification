# Chapter 4 evidence report — current repository

Audit date: 2026-10-11. Repository HEAD: `8b91b70166f996635671054bb16243bb394d3f39`.

Repository root: `D:/1. UNIVERSITY/1. THESIS PR LAB/EXPERIMENT/Thesis-Mamba for CVD using ECG`.
All paths below are relative to that exact root. Line numbers are 1-based; notebook cell numbers are 0-based. This is an evidence report, not thesis prose. No internet sources were accessed. Values marked “README claim” are repository statements, not independently verified upstream facts.

The audit recomputed every manifest row and inspected every NPZ signal in the archive. It also inspected current loading/training code, saved configurations, submission metadata, experiment metrics, the analysis notebook, and reports. The original raw datasets and their preparation pipeline are not present in the inspected data package. Thus upstream sizes, exclusions, label mapping, and original split construction cannot be reconstructed reliably.

## A. Concise verified facts tables

### Experimental corpus and splits

| Dataset key / thesis name | Train | Validation | Test | Retained total | Unique stored patient IDs | Verified original published size |
|---|---:|---:|---:|---:|---:|---|
| `ptbxl` / PTB-XL | 15,276 | 2,217 | 4,306 | 21,799 | 21,799* | Unresolved |
| `cpsc2018` / CPSC2018 package group | 7,165 | 1,043 | 2,122 | 10,330 | 10,330* | Unresolved |
| `chapman_shaoxing` / Chapman–Shaoxing package group | 31,774 | 4,496 | 8,882 | 45,152 | 45,152* | Unresolved |
| Combined | **54,215** | **7,756** | **15,310** | **77,281** | **77,281*** | Unresolved |

Evidence: `data/processed/ecg_3_datasets/manifest.csv`, header line 1; Chapman rows lines 2–45153, CPSC lines 45154–55483, PTB-XL lines 55484–77282. Recomputed results: `docs/chapter4_audit/manifest_audit.json`, `groups.<dataset>.splits`, `records`, and `patients_unique_stored_ids`. Computation: `docs/chapter4_audit_manifest.py`, group loop.

*These are counts of stored identifiers, not verified counts of people. Every `patient_id` equals the record-specific `__id-...__` component, in all 77,281 rows. There are no repeated stored IDs. The repository does not supply a crosswalk to independently verified person identifiers. Do not state that these counts establish 77,281 distinct patients.

For every dataset, train–validation, train–test and validation–test stored-ID intersections are zero; record-ID intersections are also zero because IDs are unique across the manifest. Actual person overlap is unresolved. The assignments are supplied in `data/split_manifest.csv`; official-versus-custom origin and patient-grouped-versus-record-random generation are unresolved. The current repository imports record assignments; it does not construct these initial splits. [Evidence B2]

The total is the retained experimental corpus, not the number used for training in every run. Phase 4 uses target-training subsets, and pilot/smoke options can restrict rows. See B6.

### Signal properties and exclusion scope

| Dataset | Verified archive rate | Verified archive dimensions | Archive duration (`samples / fs`) | Model ECG input per record | Excluded between provided metadata and prepared manifest |
|---|---:|---|---|---|---:|
| PTB-XL | 100 Hz | All `(1000, 12)` | All 10 s | `[12,1000]` | 0 |
| CPSC2018 package group | 100 Hz | `(L,12)`, L=600–14,400 | 6–144 s | `[12,1000]` | 0 |
| Chapman–Shaoxing package group | 100 Hz | All `(1000, 12)` | All 10 s | `[12,1000]` | 0 |

Evidence: complete archive scan in `docs/chapter4_audit/signal_audit.json`, `datasets.<dataset>.shapes`, `fs`, `dtypes`; derived summary in `docs/chapter4_audit/signal_summary.json`. Every archive signal is float32, has 12 channels, and contains keys `signal,fs`. All 77,281 manifest members exist; no duplicate or unreferenced file members; no read errors. These are processed signal properties, not proof of raw recording properties or physical lead order.

**Original recording claims only:** `README.md:79` describes PTB-XL as 12-lead, 10-second data distributed at 100/500 Hz; `README.md:80` describes CPSC2018/CPSC-Extra as originally 6–60 seconds at 500 Hz; `README.md:81` describes the Chapman group as 12-lead data at 500 Hz, without giving original duration. Raw headers are unavailable to verify these claims. In particular, 6–60 seconds does not describe the entire retained CPSC archive: 37 records exceed 60 seconds. Do not substitute archive duration for verified original duration.

**Original-dataset exclusions:** whether any original records were excluded, how many, and why are unresolved for all three datasets. Zero exclusions is verified only from the supplied metadata/split package to the prepared manifest. No original release inventory or exclusion log was located. Do not calculate exclusions by subtracting an externally remembered headline size.

### Six-label class distribution

| Dataset | NORM | MI | STTC | CD | HYP | OTHER | All six zero | At least two positive labels |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PTB-XL | 9,069 | 5,469 | 5,235 | 4,898 | 2,649 | 41 | 370 | 4,707 |
| CPSC2018 | 918 | 1,850 | 3,002 | 3,177 | 223 | 1,185 | 1,028 | 940 |
| Chapman–Shaoxing | 6,438 | 205 | 13,823 | 6,756 | 1,805 | 1,040 | 19,558 | 4,103 |
| Combined | **16,425** | **7,524** | **22,060** | **14,831** | **4,677** | **2,266** | **20,956** | **9,750** |

Evidence: manifest label columns; `docs/chapter4_audit/manifest_audit.json`, `groups.<dataset>.labels` and `label_cardinality`. All label values were checked and are binary. Counts are positive-record counts per label. Their sum can exceed the record count because a record can have multiple positive labels; an individual class count cannot exceed its dataset size. A sum need not exceed the size: all-zero records also exist. Multi-label records and all-zero records are retained. OTHER is not the complement of the first five classes. [Evidence B3]

### Demographics available in the processed metadata

These are **record-level summaries of stored fields**, not independently verified population/patient statistics. Means exclude missing ages; medians use nonmissing ages. No ages were imputed or discarded for these calculations. Gender categories are reported verbatim, without assuming a clinical sex definition.

| Dataset | Mean stored age | Median | Nonmissing ages | Missing age | Male | Female | Unknown gender | Blank gender |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PTB-XL | 59.54 | 61 | 21,506 | 293 | 10,445 | 11,354 | 0 | 0 |
| CPSC2018 | 61.40 | 64 | 10,318 | 12 | 5,542 | 4,788 | 0 | 0 |
| Chapman–Shaoxing | 58.21 | 61 | 45,097 | 55 | 25,454 | 19,676 | 22 | 0 |
| Combined | **59.01** | **62** | **76,921** | **360** | **41,441** | **35,818** | **22** | **0** |

Evidence: `data/metadata.csv:1` fields `gender,age`, identical fields in processed manifest; `docs/chapter4_audit/manifest_audit.json`, `groups.<dataset>.age` and `.gender`. Notebook cell 12 / lines 1028–1034 corroborates the combined summary. Stored age ranges: PTB-XL 2–89; CPSC 1–92; Chapman 0–89. The package does not document age censoring, de-identification, or whether zero has special meaning; do not characterize these as uncensored patient ages. The numeric age summaries are reproducible, but demographic interpretation remains limited by upstream provenance.

## B. Detailed evidence notes

### B1. Sources, dataset identity, counts and retention

Actual inputs are `data/metadata.csv`, `data/split_manifest.csv`, and `data/signals.tar`; the configured model manifest is `data/processed/ecg_3_datasets/manifest.csv` (`configs/ecg_3_datasets.yaml:1–14`). `data/README.md:3–27` identifies these as supervisor-provided files and documents the manifest-generation step.

`prepare_ecg_3_datasets.py:25–30` supplies the input/output defaults. Lines 58–80 read the package and left-join splits to metadata on `(record_id,patient_id)`, validating one-to-one matches. Lines 82–100 reject missing signal paths and copy demographics/labels into an ordered manifest; lines 103–113 validate split names and tar membership. Missing tar members cause an error, not selective exclusion. This script does not parse original ECG files, map diagnoses, create the initial splits, filter signal quality, or resample signals.

Current metadata, split manifest, and prepared manifest each contain 77,281 unique record IDs. Record sets are identical. Every shared metadata field and every split/patient/dataset assignment agrees after a record-ID join. All referenced signals exist. Hence zero records are dropped by this local preparation step. Evidence: `manifest_audit.json`, top-level set-difference and mismatch fields; `signal_audit.json`, membership fields.

The CPSC group contains 6,877 `A`-prefixed and 3,453 `Q`-prefixed record IDs (`manifest_audit.json`, `groups.cpsc2018.record_id_prefixes`). `README.md:75,80` explicitly describes this group as CPSC2018/CPSC-Extra. The prefix counts alone are not a verified original-release allocation. The Chapman group has 45,152 `JS` identifiers; README line 81 points to a large-scale arrhythmia resource. Do not silently identify this corpus with a differently sized upstream release sharing the Chapman–Shaoxing name. Original published cohort counts, release reconciliation and patient crosswalks are absent.

### B2. Split construction and patient independence

`data/split_manifest.csv:1` has only `dataset,record_id,patient_id,split`. The processed manifest preserves these values exactly. `scripts/prepare_ecg_3_datasets.py:75–80` imports the assignments, and `src/datasets/ecg_3_datasets.py:41–44` filters them by requested split/dataset. Neither implements original fold generation, stratification, seed selection, or person grouping.

`README.md:97` and notebook cells 1, 3, 5 and 7 call the assignments “official.” No official fold field, original split-generation script or validation against a source dataset's official protocol was located. Treat “official” as an unsupported provenance description. Safe wording for the methods table is “provided split manifest; original generation protocol unavailable.” The observed assignments are record-disjoint. They are not verified patient-disjoint, because stored patient IDs are record-derived in every case.

Unique IDs and all three pairwise intersections were computed separately for each dataset and combined; see `manifest_audit.json`, `overlap_patient_ids`, `missing_patient_ids`, `patient_id_equals_record_stem`, and `files.*.duplicate_record_ids`. No patient IDs are blank. The existing notebook's 77,281 “Number of patients” is just `patient_id.nunique()` (cell 6, line 493), not independent patient validation.

### B3. Label harmonization: what is and is not implemented

Exact target order is **NORM, MI, STTC, CD, HYP, OTHER** (`src/datasets/ecg_3_datasets.py:14–16`; `configs/ecg_3_datasets.yaml:4–10`). Targets are six binary indicators, returned as float32 without one-hot conversion or remapping (`src/datasets/ecg_3_datasets.py:138–141`). Training uses `BCEWithLogitsLoss` (`src/training/train.py:365`); no target argmax is used in the loader/training path.

| Dataset | Original label vocabulary | Original-to-six mapping | Construction of OTHER | Upstream dropped labels/records |
|---|---|---|---|---|
| PTB-XL | Not available in provided metadata | Not present in inspected repository | Not documented | Unresolved |
| CPSC2018 | Not available in provided metadata | Not present in inspected repository | Not documented | Unresolved |
| Chapman–Shaoxing | Not available in provided metadata | Not present in inspected repository | Not documented | Unresolved |

`data/metadata.csv:1` already contains the six `diagnostic_superclass__...` columns. `scripts/prepare_ecg_3_datasets.py:71–73,97–100` merely detects and copies those columns. There is no recoverable original diagnostic code list, mapping table, or harmonization transform in these files. Do not insert a remembered SCP-code or challenge-class mapping into this evidence report.

Multi-positive targets are preserved. All-zero targets are also preserved: examples occur at processed manifest line 5 (Chapman JS00020), line 45155 (CPSC A0003), and line 55648 (PTB-XL 10736). All-zero counts are in table A. They cannot be interpreted as clinically negative or missing annotation without upstream documentation. OTHER is a supplied indicator, not computed in the loader. Its construction remains unknown; the all-zero rows prove it is not a universal fallback.

A visualization-specific exception must not be mistaken for harmonization: `scripts/visualize_embeddings.py:42–48` assigns the first positive label to a plotting category and assigns OTHER when no label is positive. This changes plot coloring only; it does not define the training targets. Plot categories therefore cannot be used as the six-class distribution table.

### B4. Actual preprocessing and quality handling

| Item | Verified current implementation | Exact source |
|---|---|---|
| Input channels | Requires a 2D array with one dimension equal to 12; accepts either orientation; otherwise raises | `src/datasets/ecg_3_datasets.py:99–110`; config lines 12–14 |
| Lead identities/order | 12 channels verified; loader does not read/reorder named leads | Same code; archive keys are only `signal,fs` |
| Sampling frequency | All archived `fs` values are 100; loader reads the value but does not enforce or change it | Loader lines 94–97,125,142; full signal audit |
| Target sampling-rate config | No resampling/target-rate parameter in main data config | `configs/ecg_3_datasets.yaml:1–14` |
| Resampling algorithm | None implemented in current loader/preparation script; upstream method unknown | Entire loader and `scripts/prepare_ecg_3_datasets.py` |
| Target length | 1,000 samples | Config line 13; loader line 33 |
| Long records | Deterministic center crop, start `(length-1000)//2`, then 1,000 samples | Loader lines 112–115 |
| Short records | Right-side constant-zero padding along time axis | Loader lines 116–118 |
| Normalization | `(x-mean)/max(std,1e-6)` over time, separately for every lead of every record; NumPy default population standard deviation | Loader lines 128–131 |
| Operation order | Shape correction/crop/pad first; normalization second; channel-first transpose last | Loader lines 125–136 |
| Dataset-wide fit | No training-set mean/std fit; each item normalizes itself | Loader lines 121–142 |
| NaNs/infinities | No imputation, `nan_to_num`, or rejection in loader; ordinary mean/std would propagate NaNs | Loader lines 94–97,125–131 |
| Missing signals | Missing member/read failure raises, not silent skipping | Loader lines 88–93; preparation lines 108–113 |
| Filtering | No bandpass/notch/baseline filter in current preparation/loader | Same two source files |
| Signal-quality exclusion | No implemented quality-score, flat-lead or all-zero-label exclusion | Same files; manifest retention checks |

Archive-wide verification found zero NaN values, zero infinite values and zero unreadable signals. This establishes the inspected archive's state, not what preprocessing may have removed upstream.

CPSC length handling: 6,489 records are longer than 1,000 samples and are center-cropped; 10 are shorter and are right-padded; 3,831 already have 1,000 samples. PTB-XL and Chapman require neither operation in this archive. Evidence: `signal_summary.json`, derived from every shape in `signal_audit.json`. Since padding precedes normalization, padded values generally become nonzero after centering; do not say padding remains zero in the final tensor.

The archive scan also found records with at least one channel for which NumPy `std(axis=0)==0`: Chapman 1,495; CPSC 26; PTB-XL 1. These records remain in the corpus. This is a computational flat-channel check, not a clinical quality assessment or proof of missing named leads. The loader floors the denominator at 1e-6. Upstream filtering, missing-lead handling, units/calibration and resampling provenance are unresolved.

### B5. Final model input, including the TiRex exception

The ECG loader returns float32 `[12,1000]`; ordinary batching yields **`[B,12,1000]`**, with float32 targets **`[B,6]`** (`src/datasets/ecg_3_datasets.py:135–141`). `src/training/train.py:183–207` uses the configured length/channels and DataLoader; lines 215–222 pass `batch['signal']` directly to the model. B is the actual batch size, including a possibly smaller final batch.

Runtime verification loaded a two-record batch for all nine dataset/split combinations; each produced `[2,12,1000]`, targets `[2,6]` and `fs=100`. Evidence: `docs/chapter4_audit/loader_audit.json`; reproducible script `docs/chapter4_audit_loader.py`. This runtime check samples batches; the archive shape/frequency/finite-value audit is exhaustive.

The current repository also contains TiRex experiments. Its frozen ECG embedder receives `[B,12,1000]`, but its classification head receives cached embeddings, not raw ECG tensors. `src/models/tirex_frozen.py:24–29` requires `[B,embedding_dim]`; lines 145–157 pass ECGs into the frozen embedding model. `runs/Phase 4.1/tirex/heads/ptbxl/config.json:7,24–28` records embedding dimension 73,728, so that saved head uses `[B,73728]`. Do not claim every module in every experiment directly receives `[B,12,1000]`.

### B6. Experiment-specific usage and provenance

`src/training/train.py:177–180` optionally takes the first `max_samples` rows, and lines 358–362 apply separate train/validation/test limits. Default CLI limits are None (lines 72–74). Thus corpus totals do not prove every historical pilot run used every record. Resolved data configs alone do not preserve every historical CLI override.

Phase 4 draws nested prefixes of one seeded NumPy permutation of target-training indices (`src/training/phase4.py:170–204`) with `ceil(N*fraction/100)` samples. This is subsequent training-subset selection, not creation of the initial train/validation/test split. Example: `runs/phase4/ptbxl_to_cpsc2018/mamba/frac_10/seed_42/test_metrics.json:18–19` records 717 selected training examples from 7,165 available. The 1%, 5%, 10%, 25%, 100% CPSC counts in `results/phase4_analysis/report.md:20–24` are 72, 359, 717, 1,792, 7,165 and refer only to target training.

All 70 discovered `config_used.yaml` files under runs/results share the same data configuration: six ordered labels, 12 channels, 1,000 samples and z-score normalization. All 41 discovered `submission_metadata.json` files record the current manifest SHA-256. Their available-train/validation/test counts agree with the current manifest. All 42 discovered selected-target-training CSVs have unique record IDs and zero IDs outside the manifest training split. These checks are recorded with individual paths in `artifact_audit.json` and `provenance_checks.json`. They do not prove person-level independence or establish archive-byte identity at every historical run.

A specific provenance limitation is preserved in `results/phase4_analysis/report.md:22,26,115`: the PTB-XL-to-CPSC Mamba 10% run lacks submission metadata/config, although core run outputs and its selected-target-training CSV exist. Do not claim hash-backed identity for every run.

The balanced PTB-XL GRU experiment samples with replacement; it does not change the corpus manifest (`scripts/run_balanced_class_experiment.py:160–183`). Its artifact `runs/Phase 4.1/balanced_class/ptbxl/gru/balance_metadata.json:10–24` records 15,276 training records and training-only positive counts. These are not full-corpus class counts and sampled epoch frequencies need not equal the manifest distribution.

### B7. Discrepancies and authoritative sources

| Discrepancy / limitation | Evidence | Authoritative interpretation |
|---|---|---|
| “Official” split wording without verified upstream protocol | README line 97; notebook cells 1/3/5/7 | `split_manifest.csv` is authoritative for assignments only. Original official/custom status and generation algorithm remain unknown. |
| Notebook calls 77,281 unique IDs “patients” | Notebook cell 6 / line 493; current ID audit | Report records/unique stored IDs. Real patient count and person overlap cannot be verified from record-derived IDs. |
| README describes all stored arrays as 1000×12 | README lines 79–81; notebook cell 14 already shows CPSC 1100×12; complete archive scan | Archive is authoritative for stored shapes; loader is authoritative for final 1000-sample input. |
| CPSC 6–60 s description does not cover retained group | README line 80; archive has 37 records over 60 s, max 144 s | Report retained processed range 6–144 s; original recording provenance remains unresolved. |
| CPSC/Chapman names may imply a narrower upstream cohort | README lines 75/80/81; observed A/Q and JS IDs | Retain exact package keys/counts and state package composition as documented. Do not import another release's headline size. |
| OTHER plot fallback differs from actual target column | `scripts/visualize_embeddings.py:42–48`; 20,956 all-zero targets | Metadata/manifest label columns govern training and class statistics; plot coloring is not harmonization. |
| Fractional-run and balanced-training counts differ from corpus totals | Phase 4 metrics/report; balanced metadata | Use persisted selected IDs/counts for each run; use current manifest for Chapter 4 corpus totals. These differences are intentional scope differences. |
| Historical run provenance is incomplete for one named run | `results/phase4_analysis/report.md:22,26,115` | State the missing submission metadata; do not extend verified hashes to that run. |
| “All models take ECG tensors” overlooks cached embedding heads | TiRex saved config and head implementation | ECG model entry is `[B,12,1000]`; saved TiRex classifier head is `[B,73728]`. |

No numeric disagreement was found between current metadata/splits/manifest, the notebook's combined record/split/class/demographic outputs, and the checked submission counts. No separately named old progress report was located; current report files, notebook outputs and backups were searched. Claims in an external/unavailable progress report cannot be reconciled by this repository-only audit. Original raw-versus-retained size differences cannot be quantified without original inventories.

## C. Uncertainties and unresolved items

1. Original published record/patient counts and exact release identity for each component; original raw data are absent.
2. Whether any original records were excluded upstream, exact excluded IDs/counts, and reasons. Only local package-to-manifest retention is verified as complete.
3. Original labels, original-to-six mapping table/code, and exact OTHER semantics. The all-zero targets particularly need clarification from the package producer.
4. Valid person identifiers or a record-to-person crosswalk; true patient counts and true inter-split person overlap.
5. Initial split-generation code, seed, stratification/grouping method and proof of official-versus-custom status.
6. Upstream resampling algorithm, filter parameters, signal-quality exclusions, physical units, named-lead order and handling of missing leads.
7. Original recording durations and acquisition sampling rates beyond README assertions; raw headers are needed for verification.
8. Demographic field definitions, age units/censoring/de-identification, and meaning of stored zero age. Report the stored summaries only with this qualification.
9. Per-run execution coverage for historical pilots and any unrecorded CLI sample limits; manifest membership is not a per-epoch exposure log. Historical signal-archive byte identity is not established by a manifest hash.

## D. Values safe to report in the thesis

- Retained corpus: **21,799 PTB-XL; 10,330 CPSC2018 package-group; 45,152 Chapman–Shaoxing package-group; 77,281 total**. Identify these as processed experimental-manifest counts.
- Use the exact train/validation/test and six-label tables in A. State that the supplied split manifest was preserved and assignments are record-disjoint. Do not assert verified patient-disjoint splitting or official dataset folds.
- Report **zero local exclusions from the provided 77,281-record package**, while leaving original-dataset exclusions unresolved.
- Use target order **NORM, MI, STTC, CD, HYP, OTHER**, multi-label targets, and explicitly disclose **20,956 retained all-zero target vectors**. Do not invent their clinical meaning or an OTHER mapping.
- Report archived **100 Hz, 12-channel float32 signals**, deterministic crop/right padding to **1,000 samples**, per-record/per-lead z-score normalization after length adjustment, and ECG input **[B,12,1000]**. Do not claim a known resampling algorithm. Mention the TiRex head exception when describing all experiments.
- Report pre-loader processed durations as **10 s PTB-XL, 6–144 s CPSC group, 10 s Chapman group**, clearly distinguished from original acquisition duration.
- Demographic values in A are safe only as descriptive summaries of stored record metadata; avoid presenting them as verified unique-patient demographics.
- Leave original published cohort sizes, true patient counts, exact upstream exclusions, mapping rules and resampling method unreported until provenance documents are supplied.

### Reproduction and evidence files

Run from the repository root using the existing environment:

```powershell
.venv/Scripts/python.exe docs/chapter4_audit_manifest.py
.venv/Scripts/python.exe docs/chapter4_audit_signals.py
.venv/Scripts/python.exe docs/chapter4_audit_loader.py
.venv/Scripts/python.exe docs/chapter4_audit_artifacts.py
.venv/Scripts/python.exe docs/chapter4_audit_provenance.py
```

Reports reside under `docs/chapter4_audit/`. The signal script scans the entire archive without extracting it. Source data, training code, configs and existing experimental outputs were not modified.

Source SHA-256 values:

- `data/metadata.csv`: `8a33cd59f45f19f60c20adc2794ae1d7171cd194907221602655f3f496c1ecb7`
- `data/split_manifest.csv`: `7c31d25dd05f126f945c62af892de437b6b0d0a1b73975c6f7370afa3b3a7c44`
- `data/processed/ecg_3_datasets/manifest.csv`: `1b7792a4c658a124443384dce1f9f395c696f35fbfe49f636b57ad7e66270f85`
