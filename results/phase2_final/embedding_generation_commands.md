# Phase 2 Final Embedding Generation Commands

Embedding PCA/t-SNE figures were not generated locally because full test-split embedding extraction is impractical on CPU for the selected checkpoints, especially the Mamba models. A local CPU attempt on PTB-XL GRU was stopped before completion and produced no embedding array output.

Run the commands below on the HPC/GPU environment from the repository root. They write intermediate `.npz` embedding arrays under `results/phase2_final/embedding_arrays/` and final PCA/t-SNE figures under `results/phase2_final/embeddings/<dataset>/`.

## PTB-XL

```powershell
.\.venv\Scripts\python.exe scripts\generate_embeddings.py --dataset ptbxl --models gru mamba --checkpoint-paths gru=results/architecture_search/ptbxl/gru_h128_l3/best.pt mamba=results/architecture_search/ptbxl/mamba_d128_l6/best.pt --output-dir results/phase2_final/embedding_arrays --device cuda

.\.venv\Scripts\python.exe scripts\visualize_embeddings.py --embedding-dir results/phase2_final/embedding_arrays --dataset ptbxl --models gru mamba --output-dir results/phase2_final/embeddings/ptbxl
```

Expected figures:

- `results/phase2_final/embeddings/ptbxl/gru_pca.png`
- `results/phase2_final/embeddings/ptbxl/gru_tsne.png`
- `results/phase2_final/embeddings/ptbxl/mamba_pca.png`
- `results/phase2_final/embeddings/ptbxl/mamba_tsne.png`

## Chapman-Shaoxing

```powershell
.\.venv\Scripts\python.exe scripts\generate_embeddings.py --dataset chapman_shaoxing --models gru mamba --checkpoint-paths gru=results/architecture_search/chapman_shaoxing/gru_h128_l3/best.pt mamba=results/architecture_search/chapman_shaoxing/mamba_d128_l6_s16/best.pt --output-dir results/phase2_final/embedding_arrays --device cuda

.\.venv\Scripts\python.exe scripts\visualize_embeddings.py --embedding-dir results/phase2_final/embedding_arrays --dataset chapman_shaoxing --models gru mamba --output-dir results/phase2_final/embeddings/chapman_shaoxing
```

Expected figures:

- `results/phase2_final/embeddings/chapman_shaoxing/gru_pca.png`
- `results/phase2_final/embeddings/chapman_shaoxing/gru_tsne.png`
- `results/phase2_final/embeddings/chapman_shaoxing/mamba_pca.png`
- `results/phase2_final/embeddings/chapman_shaoxing/mamba_tsne.png`

## CPSC2018

```powershell
.\.venv\Scripts\python.exe scripts\generate_embeddings.py --dataset cpsc2018 --models gru mamba --checkpoint-paths gru=results/architecture_search/cpsc2018/gru_h128_l3/best.pt mamba=results/architecture_search/cpsc2018/mamba_d128_l6_s16/best.pt --output-dir results/phase2_final/embedding_arrays --device cuda

.\.venv\Scripts\python.exe scripts\visualize_embeddings.py --embedding-dir results/phase2_final/embedding_arrays --dataset cpsc2018 --models gru mamba --output-dir results/phase2_final/embeddings/cpsc2018
```

Expected figures:

- `results/phase2_final/embeddings/cpsc2018/gru_pca.png`
- `results/phase2_final/embeddings/cpsc2018/gru_tsne.png`
- `results/phase2_final/embeddings/cpsc2018/mamba_pca.png`
- `results/phase2_final/embeddings/cpsc2018/mamba_tsne.png`
