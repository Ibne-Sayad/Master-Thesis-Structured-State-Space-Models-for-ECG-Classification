# Phase 4 Complete Fine-tuning Analysis

All values below were read from the saved `test_metrics.json` files. Raw `runs/phase4` artifacts were not modified or rerun. This is descriptive analysis of seed 42 only; no statistical significance is claimed.

## Audit

Status: **PASS_WITH_ANOMALIES**. Expected experiments: 30; discovered metric files: 30; unique identities: 30.

Required artifacts found across expected experiments: `test_metrics.json`=30, `best.pt`=30, `last.pt`=30.

Missing experiments: 0; duplicates: 0; unexpected experiments: 0.

### Recorded anomalies

- `missing_optional_submission_artifact` — `runs/phase4/ptbxl_to_cpsc2018/mamba/frac_10/seed_42/submission_config.yaml`: submission_config.yaml is absent; core result evidence is present
- `missing_optional_submission_artifact` — `runs/phase4/ptbxl_to_cpsc2018/mamba/frac_10/seed_42/submission_metadata.json`: submission_metadata.json is absent; core result evidence is present

## Mean Macro F1 across six directions

| Fine-tuning fraction | GRU | Mamba | Mamba − GRU |
|---|---|---|---|
| 10% | 0.472354 | 0.458224 | -0.014130 |
| 100% | 0.564000 | 0.559849 | -0.004152 |

## GRU vs Mamba at 10%

| Direction | GRU F1 | Mamba F1 | Δ F1 | Winner | Δ AUROC | Δ AUPRC |
|---|---|---|---|---|---|---|
| PTB-XL → CPSC2018 | 0.440988 | 0.409428 | -0.031560 | GRU | -0.016291 | -0.006344 |
| PTB-XL → Chapman-Shaoxing | 0.387234 | 0.388130 | +0.000897 | MAMBA | -0.005765 | -0.017195 |
| CPSC2018 → PTB-XL | 0.536443 | 0.516011 | -0.020432 | GRU | -0.003882 | -0.008653 |
| CPSC2018 → Chapman-Shaoxing | 0.422261 | 0.387713 | -0.034548 | GRU | -0.018201 | -0.042769 |
| Chapman-Shaoxing → PTB-XL | 0.530571 | 0.550626 | +0.020054 | MAMBA | +0.044392 | +0.024419 |
| Chapman-Shaoxing → CPSC2018 | 0.516628 | 0.497438 | -0.019189 | GRU | -0.023532 | -0.038712 |

## GRU vs Mamba at 100%

| Direction | GRU F1 | Mamba F1 | Δ F1 | Winner | Δ AUROC | Δ AUPRC |
|---|---|---|---|---|---|---|
| PTB-XL → CPSC2018 | 0.584837 | 0.519487 | -0.065350 | GRU | -0.021817 | -0.051913 |
| PTB-XL → Chapman-Shaoxing | 0.522520 | 0.519295 | -0.003225 | GRU | -0.015452 | -0.046454 |
| CPSC2018 → PTB-XL | 0.578893 | 0.596588 | +0.017694 | MAMBA | +0.041104 | +0.059069 |
| CPSC2018 → Chapman-Shaoxing | 0.547727 | 0.537605 | -0.010122 | GRU | -0.021573 | -0.033403 |
| Chapman-Shaoxing → PTB-XL | 0.559356 | 0.627879 | +0.068524 | MAMBA | +0.008577 | +0.009082 |
| Chapman-Shaoxing → CPSC2018 | 0.590670 | 0.558237 | -0.032432 | GRU | -0.014034 | -0.022918 |

## Change from 10% to 100%

| Direction | Model | Δ F1 | Δ AUROC | Δ AUPRC |
|---|---|---|---|---|
| PTB-XL → CPSC2018 | GRU | +0.143849 | +0.064472 | +0.122105 |
| PTB-XL → CPSC2018 | MAMBA | +0.110059 | +0.058946 | +0.076535 |
| PTB-XL → Chapman-Shaoxing | GRU | +0.135286 | +0.059924 | +0.125373 |
| PTB-XL → Chapman-Shaoxing | MAMBA | +0.131165 | +0.050237 | +0.096114 |
| CPSC2018 → PTB-XL | GRU | +0.042451 | +0.060611 | +0.055902 |
| CPSC2018 → PTB-XL | MAMBA | +0.080576 | +0.105597 | +0.123624 |
| CPSC2018 → Chapman-Shaoxing | GRU | +0.125467 | +0.062607 | +0.121113 |
| CPSC2018 → Chapman-Shaoxing | MAMBA | +0.149892 | +0.059235 | +0.130478 |
| Chapman-Shaoxing → PTB-XL | GRU | +0.028784 | +0.073011 | +0.089012 |
| Chapman-Shaoxing → PTB-XL | MAMBA | +0.077254 | +0.037196 | +0.073674 |
| Chapman-Shaoxing → CPSC2018 | GRU | +0.074042 | +0.049820 | +0.063014 |
| Chapman-Shaoxing → CPSC2018 | MAMBA | +0.060799 | +0.059317 | +0.078808 |

## PTB-XL → CPSC2018 adaptation curve

### GRU

| Fraction | Macro F1 | Macro AUROC | Macro AUPRC |
|---|---|---|---|
| 1% | 0.372144 | 0.783344 | 0.461542 |
| 5% | 0.406432 | 0.813881 | 0.489926 |
| 10% | 0.440988 | 0.837322 | 0.518938 |
| 25% | 0.491671 | 0.860129 | 0.564002 |
| 100% | 0.584837 | 0.901794 | 0.641042 |

Monotonic non-decreasing: macro_f1=yes, macro_auroc=yes, macro_auprc=yes.

### MAMBA

| Fraction | Macro F1 | Macro AUROC | Macro AUPRC |
|---|---|---|---|
| 1% | 0.386862 | 0.769404 | 0.436371 |
| 5% | 0.419391 | 0.798369 | 0.490786 |
| 10% | 0.409428 | 0.821031 | 0.512594 |
| 25% | 0.485996 | 0.852511 | 0.553248 |
| 100% | 0.519487 | 0.879977 | 0.589129 |

Monotonic non-decreasing: macro_f1=no, macro_auroc=yes, macro_auprc=yes.

## Interpretation guardrails

- Macro F1 is the primary comparison metric, with Macro AUROC and Macro AUPRC retained to detect metric-specific conclusions.
- A single seed cannot estimate optimization or subset-sampling variability; differences are descriptive and must not be called statistically significant.
- A regression in one metric does not necessarily imply regression in score ranking or calibration; the three metrics should be interpreted jointly.
