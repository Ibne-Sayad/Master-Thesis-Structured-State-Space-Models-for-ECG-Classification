# Submission preparation and evidence transfer

## Preservation contract

Submission preparation changes documentation, packaging utilities, and Git selection only. It does not change existing results, checkpoints, datasets, histories, logs, models, training algorithms, or figure exports. No experiment is launched. All original artifacts stay in their current paths.

The source commit does not by itself contain the complete evidence: most `runs/` artifacts and dataset files are ignored. Existing architecture-search checkpoint files already tracked by Git are left alone; no new checkpoints are added. The two original ECG illustration source files are archive-only data.

## Package layout and selection

`scripts/prepare_submission.py` selects by explicit scientific run roots, not by copying all of `runs/`.

| Tier in inventory | Contents | Delivery |
|---|---|---|
| `small` | Source/configuration/tests/docs; original result JSONs; histories and submission metadata; split and selected-sample CSVs; final tables/figures; labelled discussion plots; original ECG illustration files; relevant historical logs; harmonized metadata/manifest | `submission/archives/lightweight_evidence.tar.gz` |
| `large` | Scientific `best.pt` files, including architecture candidates; TiRex feature chunks; existing non-smoke representation arrays | `submission/archives/large_evidence.tar` |
| `resume_only` | Scientific `last.pt` checkpoints, still in place | Indexed optional transfer; not copied into either archive |
| `external_dataset` | `data/signals.tar`, still in place | Authorized dataset channel; SHA-256 indexed; no duplicate archive copy |

The large archive is uncompressed to avoid an expensive compression workload and to permit sequential creation/verification. Original files are hashed during inventory and again while entering the archive. Archives are new files, created with exclusive paths; a failed creation leaves a `.partial` file for inspection rather than altering originals.

The package excludes virtual environments, Git internals, caches, `.job.lock`, pilot/smoke runs, redundant historical backups, and the old compact archive. This is an exclusion from the new package, not deletion from the repository. Historical logs are preserved as evidence, including failed attempts; completed metrics/histories and submission metadata govern experiment attribution.

Restricted dataset metadata and the original ECG source are included for authorized thesis review, not automatic public distribution. No credentials should be added. Check the received package's access conditions before redistributing datasets or pretrained-model artifacts.

## Build and validate

Use the installed project environment from the repository root:

```bash
python -B scripts/prepare_submission.py build
python -B scripts/prepare_submission.py verify --originals
```

`build` refuses an existing `submission/` folder and does not overwrite it. Do not remove or rebuild the final package just to update a timestamp. For a later snapshot, use a separate working copy or explicitly reviewed new output strategy. The initial `base_commit_before_submission_changes` is contextual; the file hashes identify the captured working-tree content and are not fabricated historical experiment commit IDs.

Generated lightweight records:

- `inventory.csv`: relative path, tier, role, size, original mtime, SHA-256 for every selected original.
- `SHA256SUMS`: original-file hashes; includes dataset and resume-only artifacts.
- `checkpoint_index.csv`: checkpoint paths/roles, hashes, associated JSON/configuration, recorded result identities, and explicit historical/local source-path mapping where possible. `best_epoch_in_result` is a result field, not an assertion that a `last.pt` file contains that epoch.
- `inventory_summary.json`: tier totals, preservation policy, exclusions, and source base commit.
- `source_review.csv`: classification of lightweight untracked assets at build time.
- `environment_observed.json`: current validation packages; not an historical lockfile.
- `initial_validation.json`: pure result-table checks, syntax/import checks, README file references.
- `METADATA_SHA256SUMS`: hashes of embedded package metadata.
- `archive_index.json`: archive hashes/sizes.
- `validation_report.json` and `VALIDATION_REPORT.md`: final verification and unresolved limitations.
- `PACKAGE_SHA256SUMS`: hashes for the delivered metadata and both archives; excludes itself.

The source repository tracks these small records and documentation. Archive files, raw datasets, newly encountered checkpoints, feature chunks, and ECG source data remain out of Git. A packaging manifest does not replace access to the indexed scientific files.

## Transfer and restore

Transfer the source commit plus the `submission/` directory, including both ignored files under `submission/archives/`, to the approved FAU submission storage. Use a resumable file-transfer tool such as rsync or the institutional storage client for the large archive. Git push is a separate action and has not been performed.

On Linux/macOS, from the received repository root:

```bash
sha256sum -c submission/PACKAGE_SHA256SUMS
python -B scripts/prepare_submission.py verify
```

The Python verifier works on Windows too and checks archive hashes and every archived member without extraction. If canonical JSONs have not been extracted yet, its report explicitly carries the sender's numerical validation and identifies that local numerical checks were not rerun; after restoration it can check those JSONs directly. `--originals` additionally rehashes every inventory source path; use that only where the external signal archive and resume-only checkpoints are also present.

Restore into a **new, nonexistent** directory using the existing utility:

```bash
python -B scripts/restore_submission.py --package-dir submission --destination ../thesis_submission_restored
```

This restores both tiers to their original relative layout and refuses existing destination directories, unsafe archive paths, and conflicting files. Only identical package metadata may repeat between the archives. No original location is overwritten. The large archive is not copied again into the restored tree.

Obtain `data/signals.tar` through the authorized package channel when actual ECG model execution is needed. Compare its inventory hash before use. The original metadata, split assignments, and prepared manifest are in the small archive. Optional exact-resume transfers use inventory rows with `tier=resume_only`; preserve those relative paths and hashes. Do not generate replacement checkpoints or invent missing metadata to make a received folder appear complete.

## Known historical reproducibility limitations

| Issue | Evidence and required interpretation |
|---|---|
| Unknown original random seeds | Phase 2 and hybrid trainer has no explicit seed setup/CLI; checkpoint configurations do not recover historical initialization or shuffle states. Phase 4 uses seed 42 and deterministic nested subsets. TiRex head and balancing configs record seed 42. Do not retroactively assign this seed to baselines/hybrids. |
| Configured versus completed epochs | All 18 core baseline checkpoints embed `training.epochs=20`; 17 histories end at 10 and Chapman Mamba at 9. CLI epochs are read separately from the configuration in `src/training/train.py`. These histories are preserved exactly; their difference from config is disclosed, not repaired. The exact reason for the 9-epoch history is not established. |
| Unequal comparison budgets | Original baselines have 9/10 recorded epochs, hybrids 20, balanced PTB-XL GRU 20. Architecture-search runs have their own histories. The balanced run also has a recorded seed absent from the baseline. Numerical comparisons remain descriptive; sampling or architecture is not the sole isolated cause. |
| Missing Mamba provenance | `runs/phase4/ptbxl_to_cpsc2018/mamba/frac_10/seed_42/` lacks `submission_config.yaml` and `submission_metadata.json`. Its result, embedded checkpoint/configuration, history and selected-sample record exist. Other runs' recorded hashes cannot be extended to this run. |
| Dataset harmonization | The supervisor-provided bundle already contains unified labels and preprocessed signals. Original diagnosis mapping, OTHER/all-zero semantics, filtering/resampling, release reconciliation and exclusions are not fully reconstructible from current code. |
| Split generation and people | Provided record-disjoint split assignments are preserved. Initial split-generation code, grouping/stratification and seed are unavailable. Stored patient IDs equal record-derived identifiers; true person-level independence is unverified. This is a provenance limitation, not demonstrated leakage. |
| TiRex backbone | Package version is specified separately, but saved model/embedding metadata have `revision=null`. No original backbone checkpoint is archived in this repository. Existing feature chunks and heads are preserved. Choosing a revision for future work does not recover the historical revision. |
| Historical environment/code | Requirements use compatibility ranges; no original complete environment lock is available. Available Phase 4 submission records say `git_commit=unknown`. Current installed versions are recorded only as the submission-validation environment. |
| Relocated paths | Historical absolute HPC paths and older default output roots remain untouched. Analysis reads canonical `runs/Phase 4.1/` paths. Future runs must explicitly document new roots/configurations; do not rewrite historical evidence. |
| Prediction-level reproduction | Saved tables are checked against original JSONs, not newly recomputed full-test predictions. No new training/inference or significance tests are part of this preparation. |
| Figure-specific limitation | The ECG Q marker is an explicitly manual illustrative assignment. The previous PNG-only P-label adjustment intentionally did not change its PDF. This package preserves both rather than silently revising the scientific illustration. |

## Metric and reconstruction checks

`scripts/build_thesis_results.py` has pure `table_frames()` builders used by submission validation. They link 98 unique JSON artifacts into 392 long-form metric rows and the nine final CSV tables. Submission validation compares identities and numeric values at tolerance 1e-12 without invoking the table writer or figure generators.

Rebuilding tables/figures writes derived outputs. Run those commands only in the restored reproduction copy. Per-direction comparisons must use original test Macro-F1, correct source/target identities, fraction, and seed. Architecture-selected GRU/Mamba transfer checkpoints must not be substituted into the original-default baseline comparison. The means over six directions are descriptive; no repeated-seed statistical significance is established.

## Scope of validation

The validation checks Python syntax, imports selected core modules without training, checks concrete README script/configuration paths, validates all nine CSVs against original JSONs, verifies archive members and archive SHA-256, and optionally rehashes all original inventory paths. It does not install dependencies, refactor algorithms, claim historical environment recovery, run the full test suite, or launch Slurm/GPU workloads.
