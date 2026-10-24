# Chapter 5 — Experiments and Results: evidence and figure audit

Audited 15 October 2026. Paths are relative to the repository root. **Recommendation: five core figures, one optional figure; put secondary metrics and peripheral experiments in tables.** A three-panel comparison including ResNet1D is feasible from saved results, but no existing figure implements exactly that comparison.

This was a read-only experiment audit: saved JSON/CSV/YAML, checkpoint metadata, histories, embedding metadata, plotting/evaluation code, figures, backups and the compact archive were inspected. No training, inference, evaluation, figure generation or artifact changes were performed. Only this report was created. “Verified” means supported by inspected saved evidence, not independently reproduced predictions.

## 5.1 Experimental setup and evidence coverage

### Results inventory and exact-value lookup

The nine CSVs in `thesis_results/tables/` are convenient presentation sources. Every metric in `master_results_long.csv` was compared with its referenced raw JSON: **98 unique artifacts, no missing files, no numerical disagreements above 1e-12**. CSVs use 15 significant digits; the JSON is authoritative for the full stored precision. The master table excludes architecture-search results, same-domain Phase 3 checks, tuned-threshold variants and smoke runs.

| Experiment | Verified result coverage | Exact result sources and existing figure locations |
|---|---|---|
| Original in-domain baselines | 19 test results: RNN, LSTM, GRU, Mamba, PatchTST, ResNet1D on all three datasets; Autoformer only on PTB-XL | `runs/phase2/<dataset>/<model>/test_metrics.json`; `results/phase2_results_summary.csv`, `results/phase2_results_ranking.csv`; `thesis_results/tables/in_domain_results.csv` filtered to `experiment_group=phase2_in_domain`. Figures: `results/figures/macro_f1_comparison.png`, `auroc_comparison.png`, `auprc_comparison.png` in that same directory. |
| GRU/Mamba optimization | PTB-XL: five GRU and five Mamba result folders, eight comparable verified candidates; four additional selected-model runs on CPSC/Chapman | `results/architecture_search/<dataset>/<configuration>/{test_metrics.json,config_used.yaml,history.json,best.pt}`; PTB-XL `architecture_search_summary.csv`, `gru_ranking.csv`, `mamba_ranking.csv`, `validation_architecture_comparison_verified.csv`. Figures: `results/architecture_search/ptbxl/figures/`. Selected results: `results/phase2_final/phase2_selected_models_summary.csv`; figures: `results/phase2_final/figures/`. |
| Zero-shot transfer | GRU/Mamba: 18 JSONs including six same-domain checks; ResNet1D: six external directions | `results/phase3_cross_dataset/{gru,mamba}/<model>_<source>_to_<target>.json`; `runs/Phase 4.1/phase3_zero_shot/resnet1d/resnet1d_<source>_to_<target>.json`. External results: `thesis_results/tables/zero_shot_results.csv` (18 rows). Figures: `results/phase3_cross_dataset/{figures,figures_fixed_scale}/`, `thesis_results/figures/02_zero_shot_heatmaps.pdf`, and `thesis_results/figures/phase3_resnet1d_extension/`. |
| Target fine-tuning | GRU/Mamba: 30 results; ResNet1D: 12. All six external directions at 10% and 100%; additionally GRU/Mamba PTB-XL→CPSC at 1%, 5%, 25% | `runs/phase4/<source>_to_<target>/<model>/frac_<percent>/seed_42/test_metrics.json`; ResNet1D uses `runs/Phase 4.1/resnet1d_phase4/` with the same suffix. `thesis_results/tables/{fine_tuning_results,adaptation_results,adaptation_deltas}.csv`. Earlier analyses/figures: `results/phase4_analysis/`, `results/phase4_complete_analysis/`; final figures: `thesis_results/figures/03_adaptation_macro_f1.pdf`, `03s_adaptation_macro_auprc_supplementary.pdf`. |
| PCA/t-SNE | 12 original Mamba/ResNet1D PNGs; 12 selected GRU/Mamba PNGs, six selected embedding arrays; four additional smoke PNGs | Original: `results/figures/<dataset>/{mamba,resnet1d}_{pca,tsne}.png`. Selected: `results/phase2_final/embeddings/<dataset>/{gru,mamba}_{pca,tsne}.png`; arrays: `results/phase2_final/embedding_arrays/<dataset>_<model>_test_embeddings.npz`. Smoke: `results/figures_smoke/`, `results/embeddings_smoke/`. |
| Four hybrids | GRU→Mamba, Mamba→GRU, ResNet1D→Mamba, Mamba→ResNet1D; 12 test results | `runs/Phase 4.1/hybrids/<dataset>/<model>/{test_metrics.json,config_used.yaml,history.json}`; `thesis_results/tables/hybrid_results.csv`; `thesis_results/figures/04_hybrid_ordering_comparison.pdf`, `04a_hybrid_ordering_macro_f1.pdf`, `04b_hybrid_ordering_macro_auprc.pdf`. |
| Frozen TiRex | Three source-trained heads, six external tests | `runs/Phase 4.1/tirex/heads/<source>/{config.json,validation_metrics.json,best.pt}`; `runs/Phase 4.1/tirex/evaluations/<source>_to_<target>/test_metrics.json`; embeddings under `runs/Phase 4.1/tirex/embeddings/`; `thesis_results/tables/tirex_zero_shot_results.csv`; `thesis_results/figures/05_tirex_zero_shot_comparison.pdf`, `05a_tirex_zero_shot_macro_f1.pdf`, `05b_tirex_zero_shot_macro_auroc.pdf`. |
| Class balancing | One PTB-XL GRU weighted-sampling run and original GRU comparator | `runs/Phase 4.1/balanced_class/ptbxl/gru/{test_metrics.json,config_used.yaml,balance_metadata.json,sampling_history.json}`; `thesis_results/tables/balanced_class_comparison.csv`; `thesis_results/figures/06_balanced_class_comparison.pdf`. |

Dataset keys are `ptbxl`, `cpsc2018`, `chapman_shaoxing`; angle-bracket paths above are explicit naming templates, not literal files. Final thesis figures also have matching PNG/SVG versions. `thesis_results/figures/01_in_domain_architecture_comparison.pdf` combines original GRU/Mamba/ResNet1D with all hybrids; it is **not** a selected-architecture baseline figure.

Historical evidence: `backups/phase3_cross_dataset_20260629_204646/phase3_cross_dataset/` and `backups/phase3_cross_dataset_complete_20260629_230635/phase3_cross_dataset/` contain 33 JSONs matching their current counterparts; do not count copies as independent experiments. `thesis_results_compact_20260821.tar.gz` contains 1,194 entries and 92 metric JSONs. After reconciling relocated architecture/hybrid/ResNet1D/TiRex/balancing folders, matching metric records agree. Only three additional metric records are archive-only CPSC smoke tests: members `runs/test_cpsc_{rnn,lstm,gru}/test_metrics.json` (best epoch 1; Macro-F1 respectively 0, 0.005012531328320802, 0.02097902097902098). Use archive-member notation for these, not nonexistent local paths.

Other debug evidence: `runs/test_chapman_lstm/`, `runs/phase2_smoke/`, `runs/shape_smoke/`, `runs/robust_smoke/`; exclude from headline results. `results/phase3_cross_dataset/dry_run/` is not a completed-test source. `notebooks/ecg_3_datasets_analysis.ipynb` is dataset analysis, not an additional controlled model comparison. Submission logs are under `logs/` and `logs/phase4/`. Chapman Autoformer has `runs/phase2/chapman_shaoxing/autoformer/best.pt` and eight history epochs but **no saved test metric JSON**; validation metrics must not fill that missing test cell. No completed test evidence was found for the merely configured ResNet50/Mamba→LSTM experiments.

### Evaluation and reproducibility

- **Task:** six-label multilabel classification ordered NORM, MI, STTC, CD, HYP, OTHER. ECG inputs have 12 channels and 1,000 samples; deterministic center crop/right zero padding, then per-record/per-channel z-score. Sources: `configs/ecg_3_datasets.yaml`, `src/datasets/ecg_3_datasets.py`.
- **Splits:** model loaders filter the supplied `data/processed/ecg_3_datasets/manifest.csv` by dataset and train/val/test. Original split seed, official-fold provenance, person-level grouping and upstream label harmonization are unavailable. The earlier audit `docs/chapter4_evidence_report.md`, §B2, documents record-disjoint assignments but unresolved actual person overlap. Do not claim verified patient-independent official folds.
- **Metrics:** `src/training/metrics.py::multilabel_metrics` applies sigmoid and threshold **0.5**. Macro-F1 averages all six labels (`zero_division=0`); Micro-F1 pools decisions. Macro-AUROC averages only classes with both outcomes; Macro-AUPRC is mean **average precision**, only over classes with positives. Therefore the set of classes averaged can differ across datasets/metrics. Do not describe AUPRC as trapezoidal integration. JSONs also store BCE test loss; no standard per-class test F1, accuracy, sensitivity, specificity, calibration or uncertainty intervals are present in the principal result records.
- **Training:** `src/training/train.py` uses unweighted `BCEWithLogitsLoss`, AdamW, learning rate 0.001, weight decay 0.0001, batch size 32, workers 0. The PTB-XL Autoformer checkpoint instead records **learning rate 0.0001**. Common saved configs say 20 epochs, but histories establish actual budgets: original baselines generally 10; Chapman Mamba 9; selected GRU/Mamba 10; excluded small Mamba 1; hybrids, all 42 fine-tunes and balancing 20. State completed history length, not just the YAML default. CLI epoch overrides are not written back into the saved config by the baseline trainer.
- **Checkpoint selection:** baseline/hybrid trainer and fine-tuner choose strictly improving **validation Macro-AUROC**, then test `best.pt`; this is distinct from choosing an architecture. Sources: `src/training/train.py::main`, `src/training/phase4.py::run_finetuning` (selection block), `scripts/evaluate_checkpoint.py`. No test-based epoch selection is implemented there. Original baseline/search/hybrid seeds are unrecorded; the baseline trainer does not explicitly seed RNGs. Fine-tuning, balancing and TiRex record seed **42**. No replicated-seed comparison or significance claim is justified.

## 5.2 In-domain baselines and architecture optimization

Keep the broad baseline comparison in **Table T1**: dataset × model, Macro-F1/Macro-AUROC/Macro-AUPRC; Micro-F1 and loss can be appendix columns. Input `thesis_results/tables/in_domain_results.csv`, filter `phase2_in_domain` to avoid silently including hybrids. Full-precision values are in the corresponding `runs/phase2/<dataset>/<model>/test_metrics.json` (`test_macro_f1`, `test_macro_auroc`, `test_macro_auprc`, `test_micro_f1`, `test_loss`, `best_epoch`). ResNet1D is necessary: its original test F1 is 0.5587598956666834 (PTB-XL), 0.5516407314774775 (CPSC), 0.5572944598754358 (Chapman); its AUROC/AUPRC exceed original Mamba on all three datasets. Mamba has higher original F1 only on PTB-XL. Verify values from JSON when typesetting rather than from plot labels.

### Selected architectures: exact test values

The following table uses raw JSON precision. The six GRU/Mamba paths are `results/architecture_search/<dataset>/<configuration>/test_metrics.json`; ResNet1D paths are `runs/phase2/<dataset>/resnet1d/test_metrics.json`. T2 source CSV: `results/phase2_final/phase2_selected_models_summary.csv` (six rows; add the three ResNet1D JSONs explicitly).

| Dataset | Configuration | Macro-F1 | Macro-AUROC | Macro-AUPRC | Best epoch |
| --- | --- | --- | --- | --- | --- |
| ptbxl | gru_h128_l3 | 0.5708198385709492 | 0.8891591106119617 | 0.6438463779013084 | 9 |
| ptbxl | mamba_d128_l6 | 0.5797782714891172 | 0.9030301745040851 | 0.6656766638746164 | 10 |
| ptbxl | resnet1d | 0.5587598956666834 | 0.9166941366278372 | 0.6731193350780899 | 10 |
| cpsc2018 | gru_h128_l3 | 0.5609688491011108 | 0.8882789385732934 | 0.6353635558259674 | 10 |
| cpsc2018 | mamba_d128_l6_s16 | 0.5211556323089471 | 0.8743011862987169 | 0.5887997652934612 | 9 |
| cpsc2018 | resnet1d | 0.5516407314774775 | 0.8838979015294491 | 0.6314301604032991 | 10 |
| chapman_shaoxing | gru_h128_l3 | 0.4959363911345605 | 0.9253531514304846 | 0.594017780129254 | 9 |
| chapman_shaoxing | mamba_d128_l6_s16 | 0.5365349533575763 | 0.917887370850243 | 0.569758513102603 | 10 |
| chapman_shaoxing | resnet1d | 0.5572944598754358 | 0.9290250206499273 | 0.6151422534398568 | 10 |

**Architecture settings:** selected GRU is bidirectional, hidden size 128, three layers, dropout 0.2. Selected Mamba has width 128, six layers, state size 16, convolution width 4, expansion 2, `dt_rank=16`, dropout 0.2. Its folder is `mamba_d128_l6` for PTB-XL and `mamba_d128_l6_s16` elsewhere. These differ from the original two-layer GRU and four-layer Mamba. ResNet1D uses base channels 64, stages `[2,2,2,2]`, dropout 0.2. Verify per-run architecture in the JSON and `config_used.yaml`; original baseline configurations are also embedded in `best.pt['config']['models']`.

Other original baseline checkpoint settings: RNN/LSTM are bidirectional h128/l2; PatchTST has patch length 50, stride 25, width 128, three layers, eight heads, feedforward width 256; Autoformer has width 128, three layers, eight heads, feedforward width 256, moving average 25, factor 1.0. All use dropout 0.2. Sources: `runs/phase2/<dataset>/<model>/best.pt` configuration metadata and `configs/ecg_3_datasets.yaml` (the checkpoint establishes historical settings).

**Threshold sensitivity, table/appendix only:** five saved variants exist at `runs/phase2/ptbxl/<model>/test_metrics_tuned.json` and `runs/phase2/ptbxl/threshold_tuning_summary.csv`. Global thresholds were Autoformer 0.05, LSTM/Mamba 0.25, PatchTST/ResNet1D 0.30; per-class thresholds also exist for LSTM/Mamba/ResNet1D. `scripts/evaluate_with_tuned_threshold.py` selects thresholds on validation data. Keep these distinct from the fixed-0.5 main results: e.g. ResNet1D per-class tuned F1 is **0.6171576334470289** versus main F1 **0.5587598956666834**. Some recomputed default metrics differ slightly from the original JSON (including ResNet1D AUROC/AUPRC); retain each artifact's values instead of replacing the main results silently.

The PTB-XL search covers GRU `(hidden,layers)=(64,1),(128,2),(128,3),(256,2),(256,3)`; dropout 0.1 for the smallest, 0.2 otherwise. Mamba `(width,layers,state)=(64,2,8),(128,4,16),(128,4,32),(128,6,16),(256,4,16)`; same dropout exception, other Mamba settings as above. Use **F1**, the validation-only figure `results/architecture_search/ptbxl/figures/validation_architecture_comparison_verified.png`. All eight included rows were independently checked against checkpoint configuration/validation metrics and histories. Exclude `mamba_d64_l2` (one epoch) and `mamba_d128_l4` (the existing verifier identifies inconsistent checkpoint/config/history metadata), as documented in `scripts/plot_verified_architecture_validation.py`.

**Selection ambiguity:** GRU h128/l3 has validation F1 **0.5793864887641528**, AUROC **0.9019796400257013**; h256/l2 has F1 **0.5650096947033413**, AUROC **0.9162807797894342**. Thus the transferred GRU is the highest-F1 verified candidate, not the highest-AUROC candidate. Mamba d128/l6 has validation F1 **0.5875502214067745**, AUROC **0.9116238848477592**, highest on both among included Mambas. `configs/phase4_checkpoints.yaml` proves the architectures used downstream; it does not establish a prospectively specified architecture-selection criterion. Avoid claiming universal “best architecture” or a proven validation-only selection process; legacy ranking tables also contain test scores. T2 should distinguish epoch selection by validation AUROC from the unresolved historical architecture-selection rationale.

## 5.3 Zero-shot cross-dataset generalization

All six directed external transfers exist for GRU, Mamba and ResNet1D. Phase 3 evaluates source `best.pt` on the **target test split without target optimization**, using the source checkpoint configuration and threshold 0.5 (`scripts/evaluate_checkpoint.py`). GRU/Mamba source checkpoints are the selected architectures above; ResNet1D uses its original Phase 2 checkpoint. Same-domain GRU/Mamba JSONs are sanity checks, not extra external transfers.

**T3:** six direction rows × three models, each cell F1/AUROC/AUPRC; use `thesis_results/tables/zero_shot_results.csv` with `artifact_path` retained in working notes. Exact values and source checkpoint paths are in each raw JSON; ResNet1D must not be omitted by using only the older `results/phase3_cross_dataset/phase3_combined_summary.csv`.

Descriptive means across the six directions (rounded to six decimals; not sample-pooled or seed averages):

| Model | Zero-shot F1 | AUROC | AUPRC |
|---|---:|---:|---:|
| GRU | 0.333504 | 0.756132 | 0.404423 |
| Mamba | 0.340716 | 0.758097 | 0.408688 |
| ResNet1D | 0.336559 | 0.753108 | 0.416212 |

Mamba has the highest F1 in five of six directions, with small margins in several; ResNet1D leads CPSC→Chapman. These are descriptive outcomes, not evidence of significant superiority. The existing figure `thesis_results/figures/phase3_resnet1d_extension/phase3_resnet1d_zero_shot_macro_f1.pdf` already includes all three models. Use it as the design/reference source for F2(b), not an additional figure if F2 is assembled.

## 5.4 Target-domain adaptation and the three-panel comparison

Fine-tuning restores the source model architecture and all model weights, optimizes all parameters on target-training subsets, selects on full target validation, and tests on target test (`src/training/phase4.py`). Seed 42 defines one NumPy permutation; subsets are nested prefixes with `ceil(N × percentage/100)` records. This is not class-stratified subset selection. `selected_target_train_samples.csv` and `runs/phase4/splits/<source>_to_<target>/seed_42/` preserve selection evidence. All three models have 10% and 100% results in all directions. Only GRU/Mamba PTB-XL→CPSC have 1/5/25% results; **do not interpolate missing ResNet1D low-label results**.

**T4:** use `thesis_results/tables/fine_tuning_results.csv` and `adaptation_deltas.csv`: direction × model, 10% and 100% F1/AUROC/AUPRC and zero→100% changes. `results/phase4_complete_analysis/phase4_results_consolidated.csv` covers only the older 30 GRU/Mamba results. All 42 raw fine-tuning JSONs record `architecture`, `random_seed`, `pretrained_checkpoint`, selected/available train counts, `best_epoch`, all four metrics and loss; the same run folders contain saved configs/histories. HPC absolute checkpoint paths in JSON map to the repository-relative checkpoints in `configs/phase4_checkpoints.yaml`.

| Model | 10% mean F1 / AUROC / AUPRC | 100% mean F1 / AUROC / AUPRC |
|---|---|---|
| GRU | 0.472354 / 0.847578 / 0.534411 | 0.564000 / 0.909318 / 0.630498 |
| Mamba | 0.458224 / 0.843698 / 0.519536 | 0.559849 / 0.905452 / 0.616075 |
| ResNet1D | 0.471540 / 0.872365 / 0.544804 | 0.571859 / 0.917799 / 0.655999 |

Means are rounded descriptive averages over six directions. ResNet1D has the highest three-metric mean at 100%; GRU narrowly leads mean F1 at 10%. Fine-tuning improves F1 over zero-shot for all 18 model/direction combinations at both common fractions. These observations support adaptation, not a claim that pretrained models beat a budget-matched target-only control: the original target-only training budgets/seeds differ.

### F2: feasible, but requires a new composition

**Proposed output, not created:** `thesis_results/figures/chapter5_three_panel_comparison.pdf` (optionally matching PNG/SVG). One metric, **Macro-F1**, common [0,1] y-axis and consistent GRU/Mamba/ResNet1D colors:

| Panel | Recommended content | Exact inputs |
|---|---|---|
| (a) In-domain | Three datasets; selected GRU/Mamba and original ResNet1D trained on the matching dataset | `results/phase2_final/phase2_selected_models_summary.csv` plus `runs/phase2/ptbxl/resnet1d/test_metrics.json`, `runs/phase2/cpsc2018/resnet1d/test_metrics.json`, `runs/phase2/chapman_shaoxing/resnet1d/test_metrics.json` |
| (b) Zero-shot | Six directed external transfers; source models unchanged | `thesis_results/tables/zero_shot_results.csv` |
| (c) Fine-tuned | The same six directions/order as (b), 100% target-training fraction, seed 42 | `thesis_results/tables/fine_tuning_results.csv`, filter `fine_tuning_fraction=100` |

This yields nine in-domain and 18 observations per external panel, with no missing result cells. Panel (a) is an independently target-trained reference when comparing to (b)/(c), **not** an earlier point of the same transferred model. Identify the target dataset in every direction label. Put 10% adaptation in F3/T4. Keep AUROC/AUPRC in T2–T4 rather than expanding this to nine panels. Do not attach error bars to single saved runs.

Existing useful components: `thesis_results/figures/01_in_domain_architecture_comparison.pdf` (must change GRU/Mamba variants and remove hybrids for panel a); `thesis_results/figures/phase3_resnet1d_extension/phase3_resnet1d_zero_shot_macro_f1.pdf` (panel b); `thesis_results/figures/03_adaptation_macro_f1.pdf` (100% endpoints for panel c). Simply combining these existing graphics would preserve a configuration mismatch. The new composition is a plotting task only; no new experiments are needed.

Exact example illustrating the three regimes and fine-tuning fractions, from saved JSONs:

| CPSC test regime | Model | Macro-F1 | Macro-AUROC | Macro-AUPRC |
| --- | --- | --- | --- | --- |
| CPSC in-domain | gru | 0.5609688491011108 | 0.8882789385732934 | 0.6353635558259674 |
| CPSC in-domain | mamba | 0.5211556323089471 | 0.8743011862987169 | 0.5887997652934612 |
| CPSC in-domain | resnet1d | 0.5516407314774775 | 0.8838979015294491 | 0.6314301604032991 |
| PTB-XL zero-shot | gru | 0.3937043048856337 | 0.7448175222048682 | 0.4264542449358936 |
| PTB-XL zero-shot | mamba | 0.3953211196726447 | 0.7563562543244456 | 0.43205844467579285 |
| PTB-XL zero-shot | resnet1d | 0.39469550946693704 | 0.7693395284508844 | 0.44691842035142654 |
| PTB-XL 10% fine-tune | gru | 0.4409877389121108 | 0.8373221300914199 | 0.5189378922499439 |
| PTB-XL 10% fine-tune | mamba | 0.40942800901601334 | 0.8210306588259266 | 0.5125938803761173 |
| PTB-XL 10% fine-tune | resnet1d | 0.4601018735806858 | 0.8231131493184094 | 0.5049491932419703 |
| PTB-XL 100% fine-tune | gru | 0.584836744222486 | 0.9017939146525471 | 0.6410424323785731 |
| PTB-XL 100% fine-tune | mamba | 0.5194871380409379 | 0.879976930095388 | 0.5891289375355316 |
| PTB-XL 100% fine-tune | resnet1d | 0.568776318903743 | 0.8946742714865142 | 0.6476591606414316 |

The in-domain rows refer to **CPSC-trained models tested on CPSC**, while external rows use **PTB-XL source models tested on CPSC**. Their full source paths are specified in the panel-input table and inventory; the selected CPSC configuration suffixes are `gru_h128_l3` and `mamba_d128_l6_s16`.

For label efficiency use F4. GRU PTB-XL→CPSC F1 rises from **0.37214429682982014** at 1% to **0.584836744222486** at 100%; Mamba's 5% F1 **0.4193910629754216** exceeds its 10% **0.40942800901601334**. Thus a uniformly monotonic F1 improvement claim would be false. CPSC subset counts are 72/359/717/1,792/7,165 at 1/5/10/25/100%; exact sources: corresponding `runs/phase4/ptbxl_to_cpsc2018/<model>/frac_<percent>/seed_42/test_metrics.json` and `selected_target_train_samples.csv`. The missing submission-config/metadata files in the 10% Mamba folder are noted in `results/phase4_complete_analysis/phase4_audit.json`; core metrics/config/history/checkpoints exist.

## 5.5 Hybrid architectures

All four orderings ran for 20 recorded epochs. Recurrent hybrids use one bidirectional GRU layer (hidden 128) and three Mamba layers (width 128, state 16, convolution 4, expansion 2, rank 16). ResNet hybrids combine base-64 `[2,2,2,2]` ResNet stages with the same three-layer Mamba; dropout is 0.2 throughout. Exact settings: each `runs/Phase 4.1/hybrids/<dataset>/<model>/config_used.yaml` and its JSON `architecture`; implementation: `src/models/hybrids.py`.

**F5** compares ordering; **T5** contains all three principal metrics for all 12 runs. Table input: `thesis_results/tables/hybrid_results.csv`; raw JSONs retain Micro-F1, loss and best epoch. Key exact outcomes: PTB-XL GRU→Mamba F1 **0.6058021257893693**, AUROC **0.9197760116257324**, AUPRC **0.6663626041644751**; CPSC Mamba→ResNet1D **0.5943787175261873 / 0.8954347622173019 / 0.6492001855921697**; Chapman Mamba→ResNet1D **0.5788028547544047 / 0.9311342709988232 / 0.6084953637081423**. These lead hybrid F1 within their datasets. Source paths respectively end `ptbxl/gru_mamba/test_metrics.json`, `cpsc2018/mamba_resnet1d/test_metrics.json`, `chapman_shaoxing/mamba_resnet1d/test_metrics.json` under the hybrid root.

GRU→Mamba beats the reversed order in F1 on all three datasets; Mamba→ResNet1D beats its reverse in F1 on all three. Do not extend that claim to all metrics (e.g. Chapman Mamba→GRU AUPRC is higher than GRU→Mamba). The 20-versus-10 epoch budgets and unrecorded baseline/hybrid seeds prevent attributing gains over original standalone models solely to architecture.

## 5.6 Frozen TiRex and class balancing: compact tables

**T6 — frozen TiRex:** six direction rows, TiRex F1/AUROC/AUPRC alongside the three task-trained models' zero-shot values. Exact inputs `thesis_results/tables/tirex_zero_shot_results.csv` and `zero_shot_results.csv`, join by source/target. Raw sources: `runs/Phase 4.1/tirex/evaluations/<source>_to_<target>/test_metrics.json`. Example PTB-XL→CPSC: F1 **0.3451540211311522**, AUROC **0.755597664493338**, AUPRC **0.3891185638114904**, Micro-F1 **0.46561839943675193**, loss **0.8005739068820197**. Mean external F1/AUROC/AUPRC: 0.304234/0.743123/0.383835 (rounded).

This is a frozen **NX-AI/TiRex backbone plus source-supervised linear probe**, not a label-free ECG classifier. Head input dimension 73,728, six outputs; seed 42, AdamW, 20 epochs, batch 256, learning rate 0.001, weight decay 0.0001, threshold 0.5, source-validation AUROC selection. Sources: `runs/Phase 4.1/tirex/heads/<source>/config.json`, `src/training/tirex_zero_shot.py`, `configs/tirex_zero_shot_classification.yaml`. Target adaptation is explicitly false. The saved model revision is **null**, so an immutable foundation-model revision is missing. Avoid pretraining-overlap or universal foundation-model superiority claims.

**T7 — balancing:** a two-row standard-versus-weighted PTB-XL GRU table suffices; input `thesis_results/tables/balanced_class_comparison.csv`. Raw standard: `runs/phase2/ptbxl/gru/test_metrics.json`; weighted: `runs/Phase 4.1/balanced_class/ptbxl/gru/test_metrics.json`.

| Training | Macro-F1 | Macro-AUROC | Macro-AUPRC | Micro-F1 | BCE loss | Best epoch |
| --- | --- | --- | --- | --- | --- | --- |
| Standard | 0.5448748019334779 | 0.8863033683477743 | 0.643774719320051 | 0.7501496707244063 | 0.23823048514900128 | 10 |
| Weighted | 0.5710293165509771 | 0.8983182401356645 | 0.6361923479984836 | 0.7356234579616625 | 0.2675652847808292 | 10 |

Weighted sampling uses inverse positive prevalence, mean rarity over each record's positive labels, minimum rarity for zero-positive records, clipping at three times median raw weight, normalization to mean 1, replacement, train-size draws per epoch, and seed `42+epoch`. Natural validation/test sets are unchanged. Sources: saved `balance_metadata.json`, `sampling_history.json`, `config_used.yaml` in the weighted folder and `scripts/run_balanced_class_experiment.py`. Architecture is the original bidirectional GRU h128/l2, dropout 0.2. F1/AUROC improve but AUPRC/Micro-F1 decrease. The weighted run has 20 epochs versus 10 original and only its seed is known; describe an exploratory comparison, not an isolated causal benefit of balancing. No broader model/dataset balancing study is evidenced.

## 5.7 Representations and final figure selection

Representation figures are qualitative support. Saved selected arrays establish test counts/dimensions: PTB-XL 4,306, CPSC 2,122, Chapman 8,882; GRU features 256, Mamba features 128. Their `experiment_name`/epoch metadata match the selected variants, but embedded checkpoint strings point to old `runs/phase2/<dataset>/<configuration>/best.pt` locations; current checkpoints are under `results/architecture_search/`. Exact checkpoint-byte identity across that relocation was not established by the embedding metadata alone.

`scripts/visualize_embeddings.py` standardizes features before both projections; defaults are PCA 2D; t-SNE perplexity 30 (bounded for small sample counts), PCA initialization, learning rate `auto`, 1,000 iterations, random state 42. These are **code defaults**, not independently logged invocation settings for every existing PNG. Colors use the first active label; zero-positive records fall back to OTHER, obscuring multilabel membership. Do not infer diagnostic separability, causation or cross-model coordinate alignment from these plots. `results/phase2_final/embedding_generation_commands.md` says figures were not generated locally, but the arrays/PNGs now exist: that document is stale as an availability statement. Original Mamba/ResNet1D figures and smoke figures must not be substituted for selected-model representations without checking provenance.

### Recommended figure budget: five core plus one optional (six total)

| ID / section | Figure and purpose | Exact existing path or proposed output; numeric sources |
|---|---|---|
| F1 / §5.2 | Verified validation-only GRU/Mamba architecture search | **Existing:** `results/architecture_search/ptbxl/figures/validation_architecture_comparison_verified.png`; source `results/architecture_search/ptbxl/validation_architecture_comparison_verified.csv` and its per-row configuration/history/checkpoint paths. Caption must disclose exclusions and architecture-selection ambiguity. |
| F2 / §§5.2–5.4 | Supervisor's three panels: in-domain, zero-shot, 100% fine-tuned; include ResNet1D throughout | **Proposed, absent:** `thesis_results/figures/chapter5_three_panel_comparison.pdf`; exact inputs and filtering given in §5.4. This replaces separate overview baseline/zero-shot/full-fine-tune figures. |
| F3 / §5.4 | Adaptation at 0%, 10%, 100% across all six directions and all three models | **Existing:** `thesis_results/figures/03_adaptation_macro_f1.pdf`; source `thesis_results/tables/adaptation_results.csv`. Reveals direction-specific recovery that panel c alone cannot show. |
| F4 / §5.4 | Detailed low-label curve; retain the nonmonotonic Mamba result | **Existing:** `results/phase4_complete_analysis/ptbxl_to_cpsc2018_adaptation_curve.pdf`; source `results/phase4_complete_analysis/phase4_results_consolidated.csv`, filter source PTB-XL/target CPSC, and the fraction-specific raw JSONs. This curve has GRU/Mamba only. |
| F5 / §5.5 | Hybrid ordering, one combined figure | **Existing:** `thesis_results/figures/04_hybrid_ordering_comparison.pdf`; source `thesis_results/tables/hybrid_results.csv`. Prefer this single combined plot to also including `04a`/`04b` separately. |
| F6 / §5.7, optional | One paired selected GRU/Mamba PTB-XL t-SNE illustration only if representations support a stated objective | **Existing components:** `results/phase2_final/embeddings/ptbxl/gru_tsne.png`, `results/phase2_final/embeddings/ptbxl/mamba_tsne.png`; arrays `results/phase2_final/embedding_arrays/ptbxl_gru_test_embeddings.npz`, `results/phase2_final/embedding_arrays/ptbxl_mamba_test_embeddings.npz`. **Proposed paired output, absent:** `thesis_results/figures/chapter5_ptbxl_selected_tsne.pdf`. Otherwise move both to the appendix. |

Do not add separate TiRex/balancing figures, three metric-specific baseline plots, all six PCA/t-SNE sets, legacy search plots containing excluded candidates, or duplicate fixed-scale heatmaps. T1–T7 above retain the evidence without consuming figure slots. Keep their cited CSV/JSON paths in thesis working notes; proposed figure paths here are planning destinations, not files produced by this audit.

## 5.8 Claims supported and evidence still missing

Supported: architecture/metric rankings depend on dataset; zero-shot transfer substantially reduces F1 relative to the matching in-domain references; target fine-tuning improves saved external results; ResNet1D remains competitive and has the strongest average 100% adaptation metrics; hybrid ordering matters descriptively. None establishes general Mamba superiority.

Missing or unresolved: original baseline/search/hybrid seeds; prospective architecture-selection rationale; matched 20-epoch target-only controls; repeated seeds/confidence intervals; original split and patient-independence provenance; immutable TiRex revision/pretraining overlap; run-specific projection settings; full original Mamba/ResNet1D embedding-array provenance; missing test results for checkpoint-only/configured experiments. Report unavailable cells explicitly and do not promote validation, smoke or duplicate historical results to final test evidence.
