# Chapter 5: single representation recommendation

**Use only the selected Mamba CPSC2018 test-set t-SNE example.**

- Existing figure: `results/phase2_final/embeddings/cpsc2018/mamba_tsne.png`.
- Supporting saved array: `results/phase2_final/embedding_arrays/cpsc2018_mamba_test_embeddings.npz`.
- Method/display implementation: `scripts/visualize_embeddings.py`.
- **New cleaned figure needed: no.** The existing 2160 × 1740 PNG is readable and sufficient; use an explanatory thesis caption.

All 12 selected GRU/Mamba PCA/t-SNE PNGs across the three datasets were visually compared. This Mamba example shows particularly clear peripheral regions dominated by CD, MI, STTC and NORM, with residual overlap visible. It directly supports the thesis's state-space representation objective and is less crowded than Chapman-Shaoxing. PTB-XL remains useful but has more intermixing in the displayed disease regions. These are qualitative visual judgments, not measured separability rankings or evidence that Mamba outperforms GRU.

**Use t-SNE alone, not PCA or a combined figure:** its class-associated local organization is clearer than the corresponding PCA projection. Adding PCA would repeat the same example while reducing space for the useful plot.

**Provenance:** the NPZ records `model=mamba`, `dataset=cpsc2018`, `split=test`, `experiment_name=mamba_d128_l6_s16`, best epoch 9, and 2,122 embeddings of dimension 128. Its checkpoint string is the historical `runs/phase2/cpsc2018/mamba_d128_l6_s16/best.pt`; metadata supports selected-model attribution but does not establish checkpoint-byte identity after relocation. The array does not record the projection invocation, so script defaults are not verified historical t-SNE settings.

**Caption caveats:** colors represent the first active label, not all multilabel diagnoses; 194 records have multiple positive labels. The displayed OTHER category also includes 207 zero-positive records. HYP has only five displayed points, so do not claim six-class separation. t-SNE geometry is illustrative and cannot establish classifier performance or meaningful distances between clusters.

Only existing representations and supporting files were inspected. No experiments, embedding generation or artifact modifications were performed; only this note was created.
