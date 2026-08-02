# Phase 4 Fine-tuning Analysis: PTB-XL → CPSC2018 Mamba

## Scope and provenance

This report analyzes the Phase 3 zero-shot baseline and the completed Phase 4 target-domain fine-tuning runs for seed 42. All numerical values were read directly from saved JSON files; raw experiment outputs and training code were not modified or rerun.

- Canonical zero-shot source: `results/phase3_cross_dataset/mamba/mamba_ptbxl_to_cpsc2018.json`
- Phase 4 source root: `runs/phase4/ptbxl_to_cpsc2018/mamba`
- Pretrained checkpoint: `results/architecture_search/ptbxl/mamba_d128_l6/best.pt`
- Pretrained checkpoint SHA-256: `a68ecfea02c1f9a3d4449c3016d538998a3391581838686b595df0c39c82d925`
- Target training subsets are nested: 1% ⊂ 5% ⊂ 10% ⊂ 25% ⊂ 100%.

The 0% row's best epoch is the source-domain checkpoint epoch. It is not a target-domain fine-tuning epoch.

## 1. Experiment verification

| Fraction (%) | Samples | Epochs | Best epoch | Selection metric | Checkpoint | Architecture | Dataset | Output/result path | Status |
|---|---|---|---|---|---|---|---|---|---|
| 0 (zero-shot) | 0 | N/A (evaluation only) | 10 (source checkpoint) | validation Macro AUROC (source checkpoint) | results/architecture_search/ptbxl/mamba_d128_l6/best.pt | d_model=128, layers=6, d_state=16, d_conv=4, expand=2, dt_rank=16, dropout=0.2 | PTB-XL → CPSC2018 test | results/phase3_cross_dataset/mamba/mamba_ptbxl_to_cpsc2018.json | PASS |
| 1 | 72 | 20 | 4 | validation Macro AUROC | results/architecture_search/ptbxl/mamba_d128_l6/best.pt | d_model=128, layers=6, d_state=16, d_conv=4, expand=2, dt_rank=16, dropout=0.2 | PTB-XL → CPSC2018 | runs/phase4/ptbxl_to_cpsc2018/mamba/frac_1/seed_42 | PASS |
| 5 | 359 | 20 | 4 | validation Macro AUROC | results/architecture_search/ptbxl/mamba_d128_l6/best.pt | d_model=128, layers=6, d_state=16, d_conv=4, expand=2, dt_rank=16, dropout=0.2 | PTB-XL → CPSC2018 | runs/phase4/ptbxl_to_cpsc2018/mamba/frac_5/seed_42 | PASS |
| 10 | 717 | 20 | 2 | validation Macro AUROC | results/architecture_search/ptbxl/mamba_d128_l6/best.pt | d_model=128, layers=6, d_state=16, d_conv=4, expand=2, dt_rank=16, dropout=0.2 | PTB-XL → CPSC2018 | runs/phase4/ptbxl_to_cpsc2018/mamba/frac_10/seed_42 | PASS with provenance limitation: submission metadata/config absent |
| 25 | 1792 | 20 | 3 | validation Macro AUROC | results/architecture_search/ptbxl/mamba_d128_l6/best.pt | d_model=128, layers=6, d_state=16, d_conv=4, expand=2, dt_rank=16, dropout=0.2 | PTB-XL → CPSC2018 | runs/phase4/ptbxl_to_cpsc2018/mamba/frac_25/seed_42 | PASS |
| 100 | 7165 | 20 | 5 | validation Macro AUROC | results/architecture_search/ptbxl/mamba_d128_l6/best.pt | d_model=128, layers=6, d_state=16, d_conv=4, expand=2, dt_rank=16, dropout=0.2 | PTB-XL → CPSC2018 | runs/phase4/ptbxl_to_cpsc2018/mamba/frac_100/seed_42 | PASS |

All fine-tuning checkpoints were selected using maximum validation Macro AUROC, exactly as implemented in `src/training/phase4.py`. Each `best.pt` epoch equals the maximum-validation-AUROC epoch in its 20-row `history.json`, and its stored validation metrics match that history row. Fractions 1%, 5%, 25%, and 100% also have completed submission metadata whose checkpoint hash matches the source checkpoint above. The older 10% run lacks `submission_metadata.json` and `submission_config.yaml`; its identity is nevertheless consistent across `test_metrics.json`, `config_used.yaml`, `best.pt`, its 717-row selected-sample file, and its history.

## 2. Canonical test results

| Fraction (%) | Samples | Best epoch | Test loss | Macro F1 | Micro F1 | Macro AUROC | Macro AUPRC |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 10 | 0.571817 | 0.395321 | 0.509099 | 0.756356 | 0.432058 |
| 1 | 72 | 4 | 0.360253 | 0.386862 | 0.540193 | 0.769404 | 0.436371 |
| 5 | 359 | 4 | 0.329792 | 0.419391 | 0.583954 | 0.798369 | 0.490786 |
| 10 | 717 | 2 | 0.302770 | 0.409428 | 0.595779 | 0.821031 | 0.512594 |
| 25 | 1792 | 3 | 0.285251 | 0.485996 | 0.636486 | 0.852511 | 0.553248 |
| 100 | 7165 | 5 | 0.255195 | 0.519487 | 0.688000 | 0.879977 | 0.589129 |

## 3. Improvements

Relative improvements use `(metric_fraction − metric_zero_shot) / metric_zero_shot × 100`. Previous-step comparisons follow 0%, 1%, 5%, 10%, 25%, and 100% in that order.

### Macro F1

| Fraction (%) | Absolute vs 0% | Relative vs 0% | Previous step | Absolute vs previous | Relative vs previous |
|---|---|---|---|---|---|
| 0 | +0.000000 | +0.000% | — | — | — |
| 1 | -0.008459 | -2.140% | 0→1 | -0.008459 | -2.140% |
| 5 | +0.024070 | +6.089% | 1→5 | +0.032529 | +8.408% |
| 10 | +0.014107 | +3.568% | 5→10 | -0.009963 | -2.376% |
| 25 | +0.090675 | +22.937% | 10→25 | +0.076568 | +18.701% |
| 100 | +0.124166 | +31.409% | 25→100 | +0.033491 | +6.891% |
### Macro AUROC

| Fraction (%) | Absolute vs 0% | Relative vs 0% | Previous step | Absolute vs previous | Relative vs previous |
|---|---|---|---|---|---|
| 0 | +0.000000 | +0.000% | — | — | — |
| 1 | +0.013048 | +1.725% | 0→1 | +0.013048 | +1.725% |
| 5 | +0.042013 | +5.555% | 1→5 | +0.028965 | +3.765% |
| 10 | +0.064674 | +8.551% | 5→10 | +0.022662 | +2.838% |
| 25 | +0.096155 | +12.713% | 10→25 | +0.031480 | +3.834% |
| 100 | +0.123621 | +16.344% | 25→100 | +0.027466 | +3.222% |
### Macro AUPRC

| Fraction (%) | Absolute vs 0% | Relative vs 0% | Previous step | Absolute vs previous | Relative vs previous |
|---|---|---|---|---|---|
| 0 | +0.000000 | +0.000% | — | — | — |
| 1 | +0.004312 | +0.998% | 0→1 | +0.004312 | +0.998% |
| 5 | +0.058728 | +13.593% | 1→5 | +0.054416 | +12.470% |
| 10 | +0.080535 | +18.640% | 5→10 | +0.021807 | +4.443% |
| 25 | +0.121189 | +28.049% | 10→25 | +0.040654 | +7.931% |
| 100 | +0.157070 | +36.354% | 25→100 | +0.035881 | +6.486% |

## 4. Adaptation curve

Test loss decreases monotonically from 0.571817 at zero-shot to 0.255195 at 100%, while Micro F1 increases monotonically from 0.509099 to 0.688000. Macro AUROC and Macro AUPRC also increase at every target-data step. This is consistent with progressively better target-domain ranking and discrimination as more labeled CPSC2018 data become available.

Macro F1 is not monotonic. At 1%, it falls from 0.395321 to 0.386862; at 5% it rises to 0.419391; and at 10% it regresses to 0.409428 before increasing substantially at 25% (0.485996) and 100% (0.519487). Because AUROC and AUPRC improve at 10% despite the F1 regression, the 10% behavior is compatible with threshold/calibration sensitivity rather than a general loss of ranking quality. The fixed 0.5 threshold must be considered when interpreting F1.

The largest adjacent Macro F1 gain occurs from 10% to 25%. Moving from 25% to 100% adds 5,373 training records but produces smaller absolute gains: +0.033491 Macro F1, +0.027466 Macro AUROC, and +0.035881 Macro AUPRC. This indicates diminishing gain per additional labeled record beyond 25%, but not a plateau: every reported test metric still improves from 25% to 100%. Saturation therefore remains unproven.

At 100%, the absolute improvements over zero-shot are +0.124166 Macro F1, +0.123621 Macro AUROC, and +0.157070 Macro AUPRC. Their relative improvements are +31.409%, +16.344%, and +36.354%, respectively.

## 5. Training-history analysis

| Fraction (%) | Best validation AUROC epoch (value) | Best validation Macro F1 epoch (value) | Minimum validation loss epoch (value) | Selected epoch | Selection check |
|---|---|---|---|---|---|
| 1 | 4 (0.783522) | 1 (0.426542) | 3 (0.360160) | 4 | PASS |
| 5 | 4 (0.804146) | 11 (0.433029) | 3 (0.315941) | 4 | PASS |
| 10 | 2 (0.827341) | 19 (0.468999) | 2 (0.301602) | 2 | PASS |
| 25 | 3 (0.860081) | 7 (0.579395) | 2 (0.275716) | 3 | PASS |
| 100 | 5 (0.895226) | 17 (0.594163) | 2 (0.247022) | 5 | PASS |

The selected checkpoints are correct for the declared selection rule. The selected epoch need not maximize validation Macro F1 or minimize validation loss because those are different objectives. For 10%, validation AUROC and validation loss both favor epoch 2, whereas validation Macro F1 peaks much later at epoch 19. For 25% and 100%, validation Macro F1 peaks at epochs 7 and 17, respectively, after the AUROC-selected checkpoints.

All five histories show early validation optima, while later epochs generally have higher validation loss despite continued training. This is evidence of overfitting after the early adaptation stage and supports checkpointing on validation data. It does not invalidate the reported test results because the test evaluation used the predeclared validation-AUROC-selected checkpoint.

## 6. Results

Providing labeled target-domain data improves the model's CPSC2018 ranking performance across the complete adaptation curve. Macro AUROC increases from 0.756356 zero-shot to 0.879977 with all target training records, and Macro AUPRC increases from 0.432058 to 0.589129. Macro F1 shows small-data variability but reaches 0.519487 at 100%, compared with 0.395321 zero-shot. The 25% condition already attains 0.485996 Macro F1, 0.852511 Macro AUROC, and 0.553248 Macro AUPRC.

## 7. Discussion

The monotonic AUROC/AUPRC improvements indicate that target supervision progressively adapts the pretrained representation to CPSC2018. The non-monotonic Macro F1 curve is not contradictory: AUROC and AUPRC evaluate score ranking across thresholds, whereas F1 is evaluated at the fixed threshold of 0.5 and is sensitive to calibration and class-specific decision boundaries. The small 1% subset contains only 72 records, making it particularly vulnerable to class imbalance and limited positive examples. The nested subset design strengthens fraction-to-fraction comparability because each larger condition contains every record from the smaller condition.

The 25% result represents a substantial adaptation gain with 1,792 labeled records. The additional improvement at 100% shows that the model has not reached a demonstrated performance ceiling, although gains per additional sample are lower. These findings concern target-domain adaptation, not zero-shot generalization: after fine-tuning, the model has directly observed labeled CPSC2018 training data.

## 8. Limitations

1. Only one random seed is available, so sampling and optimization variability cannot be estimated.
2. No confidence intervals, hypothesis tests, or paired bootstrap comparisons are available.
3. Fractions share nested samples, but only one subset realization exists for each size.
4. Macro F1 uses a fixed threshold of 0.5; validation-only threshold tuning could change F1 without changing AUROC or AUPRC.
5. Aggregate metrics may hide class-specific regressions, especially for rare diagnoses.
6. The 10% run lacks the newer submission metadata/config artifacts, although its core outputs are internally consistent.
7. There is no target-only randomly initialized control, so the specific contribution of PTB-XL pretraining cannot be isolated from the benefit of target training.
8. Repeated inspection of one test set across fractions must not be used for hyperparameter or threshold selection.

## 9. Claims supported by the data

- For this Mamba checkpoint, transfer direction, split, subset sequence, and seed, increasing target supervision produces monotonic improvements in Macro AUROC and Macro AUPRC.
- Full-data fine-tuning has the best test loss, Macro F1, Micro F1, Macro AUROC, and Macro AUPRC among the evaluated conditions.
- Fine-tuning with 25% and 100% target data materially outperforms the zero-shot baseline on all reported metrics.
- Extremely limited fine-tuning does not guarantee an F1 improvement: the 1% condition is below zero-shot Macro F1.
- The saved checkpoints correctly implement validation-Macro-AUROC model selection.
- The histories show early validation optima and later overfitting, making checkpoint selection necessary.

## 10. Claims that should not yet be made

- The improvements are statistically significant or robust across seeds.
- Performance improves monotonically for every metric or every class.
- The curve has saturated or 25% is universally sufficient.
- PTB-XL pretraining is superior to target-only training; no such control is present.
- These findings generalize to other models, source-target pairs, ECG datasets, thresholds, or clinical populations.
- Phase 4 is still zero-shot generalization; it is supervised target-domain adaptation.

## 11. Figures

- `fraction_vs_macro_f1.png`
- `fraction_vs_macro_auroc.png`
- `fraction_vs_macro_auprc.png`

Each figure includes the canonical zero-shot baseline. No error bars are shown because only seed 42 is available.

## 12. Machine-readable artifacts

- `summary.csv`: canonical metrics table.
- `deltas.csv`: absolute and relative changes versus zero-shot and the previous fraction.
