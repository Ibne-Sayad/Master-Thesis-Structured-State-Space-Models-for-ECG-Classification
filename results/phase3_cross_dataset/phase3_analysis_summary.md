# Phase 3 Cross-Dataset Summary

## Average Cross-Dataset Performance

       macro_f1  macro_auroc  macro_auprc
model                                    
mamba  0.340716     0.758097     0.408688
gru    0.333504     0.756132     0.404423

## In-Domain Performance

model   source_dataset  macro_f1  macro_auroc  macro_auprc
mamba            ptbxl  0.579778     0.903030     0.665677
mamba         cpsc2018  0.521156     0.874301     0.588800
mamba chapman_shaoxing  0.536535     0.917887     0.569759
  gru            ptbxl  0.570820     0.889159     0.643846
  gru         cpsc2018  0.560969     0.888279     0.635364
  gru chapman_shaoxing  0.495936     0.925353     0.594018

## Highest Cross-Dataset Macro F1

mamba trained on ptbxl and tested on cpsc2018: macro_f1=0.3953.
