# Phase 2 Final In-Domain Results

Phase 2 in-domain evaluation is complete for the final selected GRU and Mamba architectures.

## Final Result Table

| Dataset | Model | Experiment | Macro F1 | Micro F1 | Macro AUROC | Macro AUPRC | Test Loss | Best Epoch |
|---|---|---|---:|---:|---:|---:|---:|---:|
| chapman_shaoxing | gru | gru_h128_l3 | 0.4959 | 0.7481 | 0.9254 | 0.5940 | 0.1433 | 9 |
| chapman_shaoxing | mamba | mamba_d128_l6_s16 | 0.5365 | 0.7346 | 0.9179 | 0.5698 | 0.1519 | 10 |
| cpsc2018 | gru | gru_h128_l3 | 0.5610 | 0.7158 | 0.8883 | 0.6354 | 0.2366 | 10 |
| cpsc2018 | mamba | mamba_d128_l6_s16 | 0.5212 | 0.6908 | 0.8743 | 0.5888 | 0.2560 | 9 |
| ptbxl | gru | gru_h128_l3 | 0.5708 | 0.7474 | 0.8892 | 0.6438 | 0.2396 | 9 |
| ptbxl | mamba | mamba_d128_l6 | 0.5798 | 0.7494 | 0.9030 | 0.6657 | 0.2500 | 10 |

## GRU vs Mamba Comparison

| Dataset | GRU Macro F1 | Mamba Macro F1 | F1 Diff | F1 Improvement | GRU AUROC | Mamba AUROC | AUROC Diff | GRU AUPRC | Mamba AUPRC | AUPRC Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ptbxl | 0.5708 | 0.5798 | 0.0090 | +1.57% | 0.8892 | 0.9030 | 0.0139 | 0.6438 | 0.6657 | 0.0218 |
| chapman_shaoxing | 0.4959 | 0.5365 | 0.0406 | +8.19% | 0.9254 | 0.9179 | -0.0075 | 0.5940 | 0.5698 | -0.0243 |
| cpsc2018 | 0.5610 | 0.5212 | -0.0398 | -7.10% | 0.8883 | 0.8743 | -0.0140 | 0.6354 | 0.5888 | -0.0466 |

## Best Model per Dataset

| Dataset | Best Model | Experiment | Macro F1 | Macro AUROC | Macro AUPRC |
|---|---|---|---:|---:|---:|
| chapman_shaoxing | mamba | mamba_d128_l6_s16 | 0.5365 | 0.9179 | 0.5698 |
| cpsc2018 | gru | gru_h128_l3 | 0.5610 | 0.8883 | 0.6354 |
| ptbxl | mamba | mamba_d128_l6 | 0.5798 | 0.9030 | 0.6657 |

## Short Interpretation

Across datasets, Mamba averages 0.5458 macro F1 versus 0.5426 for GRU. Mamba is strongest on PTB-XL and Chapman-Shaoxing by macro F1, while GRU is stronger on CPSC2018.

Average macro AUROC is 0.8984 for Mamba and 0.9009 for GRU. Average macro AUPRC is 0.6081 for Mamba and 0.6244 for GRU.

The next step is Phase 3 cross-dataset zero-shot evaluation.
