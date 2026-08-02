# Phase 3 Mamba vs GRU Model Comparison

## Average Cross-Dataset Performance

       macro_f1  macro_auroc  macro_auprc
model
mamba  0.340716     0.758097     0.408688
gru    0.333504     0.756132     0.404423

## Average Cross-Dataset Delta: Mamba Minus GRU

metric
macro_auprc    0.004265
macro_auroc    0.001965
macro_f1       0.007212

## Win Counts Across All 3x3 Source-Target Pairs

winner       GRU  Mamba
metric
macro_auprc    4      5
macro_auroc    5      4
macro_f1       2      7

## Short Interpretation

Mamba shows a small average cross-dataset advantage over GRU for macro F1, macro AUROC, and macro AUPRC. The advantage is not uniform across every source-target pair: GRU remains stronger in several CPSC2018-centered comparisons, while Mamba tends to be stronger for PTB-XL and Chapman-Shaoxing transfer settings. Overall, the Phase 3 results support a cautious interpretation that Mamba generalizes slightly better on average, but the practical difference is modest and dataset-dependent.
