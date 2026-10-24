# Chapter 5 Figure F2 — source and plotting note

Generated from existing saved test results only. No training, inference, evaluation, or experiments were run. No result JSON/CSV or checkpoint was modified. All read source files were SHA-256 checked for changes during generation.

## Direct figure inputs

- `results/phase2_final/phase2_selected_models_summary.csv`
- `runs/phase2/ptbxl/resnet1d/test_metrics.json`
- `runs/phase2/cpsc2018/resnet1d/test_metrics.json`
- `runs/phase2/chapman_shaoxing/resnet1d/test_metrics.json`
- `thesis_results/tables/zero_shot_results.csv`
- `thesis_results/tables/fine_tuning_results.csv`

## Panels and filtering

- **(a)** Independently trained in-domain reference performance on PTB-XL, CPSC2018 and Chapman-Shaoxing: selected GRU (h128/l3), selected Mamba (d128/l6/s16), and original ResNet1D. This is an independently trained reference, not a stage of the same transfer run.
- **(b)** All six external source→target directions, three models, test split, zero-shot regime, numeric fraction 0; no diagonal/in-domain rows.
- **(c)** Same directions and model order as (b), test split, fine-tuning regime, numeric `fine_tuning_fraction == 100`, seed 42; all lower fractions excluded.

Both external panels use: PTB-XL → CPSC2018; PTB-XL → Chapman-Shaoxing; CPSC2018 → PTB-XL; CPSC2018 → Chapman-Shaoxing; Chapman-Shaoxing → PTB-XL; Chapman-Shaoxing → CPSC2018.

## Schema resolution and verification

CSV metric column `macro_f1` maps to JSON `test_macro_f1`. Dataset keys `ptbxl`, `cpsc2018`, `chapman_shaoxing` map to the display names above. Fine-tuning fraction 100 means 100 percent, not 1.0. PTB-XL's selected Mamba folder is `mamba_d128_l6`; the other datasets use `mamba_d128_l6_s16`; both have state size 16. The selected-model summary supplies panel (a), rather than the consolidated original-baseline in-domain table.

The script verifies unique complete cells (9/18/18), model/dataset/direction identities, fraction/seed, finite values in [0,1], and every plotted CSV Macro-F1 against its saved JSON within absolute tolerance 1e-12. CSV values are plotted without additional rounding; JSON supplies the original ResNet1D values. This validates saved artifacts; it does not recompute predictions or metrics.

## Presentation and reproduction

Three stacked panels preserve readable full dataset/direction labels on a thesis page. All share y=[0,1]; GRU blue (#0072B2), Mamba vermilion (#D55E00), ResNet1D green (#009E73). Macro-F1 only, threshold 0.5, no error bars. PDF embeds TrueType fonts; PNG is 400 dpi (3120×3800 pixels).

Outputs: `thesis_results/figures/chapter5_three_panel_comparison.pdf` and `thesis_results/figures/chapter5_three_panel_comparison.png`. Plotting script: `scripts/plot_chapter5_three_panel_comparison.py`.

From the repository root: `.venv\Scripts\python.exe scripts/plot_chapter5_three_panel_comparison.py`. Requires matplotlib; reads CSV/JSON only. Re-running overwrites this figure pair and note only.

<details>
<summary>Exact per-observation saved JSON verification sources</summary>

| Panel | Model | Dataset / direction | Macro-F1 | Saved JSON |
|---|---|---|---:|---|
| (a) | GRU | PTB-XL | 0.5708198385709492 | `results/architecture_search/ptbxl/gru_h128_l3/test_metrics.json` |
| (a) | Mamba | PTB-XL | 0.5797782714891172 | `results/architecture_search/ptbxl/mamba_d128_l6/test_metrics.json` |
| (a) | ResNet1D | PTB-XL | 0.5587598956666834 | `runs/phase2/ptbxl/resnet1d/test_metrics.json` |
| (a) | GRU | CPSC2018 | 0.5609688491011108 | `results/architecture_search/cpsc2018/gru_h128_l3/test_metrics.json` |
| (a) | Mamba | CPSC2018 | 0.5211556323089471 | `results/architecture_search/cpsc2018/mamba_d128_l6_s16/test_metrics.json` |
| (a) | ResNet1D | CPSC2018 | 0.5516407314774775 | `runs/phase2/cpsc2018/resnet1d/test_metrics.json` |
| (a) | GRU | Chapman-Shaoxing | 0.4959363911345605 | `results/architecture_search/chapman_shaoxing/gru_h128_l3/test_metrics.json` |
| (a) | Mamba | Chapman-Shaoxing | 0.5365349533575763 | `results/architecture_search/chapman_shaoxing/mamba_d128_l6_s16/test_metrics.json` |
| (a) | ResNet1D | Chapman-Shaoxing | 0.5572944598754358 | `runs/phase2/chapman_shaoxing/resnet1d/test_metrics.json` |
| (b) | GRU | PTB-XL → CPSC2018 | 0.393704304885634 | `results/phase3_cross_dataset/gru/gru_ptbxl_to_cpsc2018.json` |
| (b) | Mamba | PTB-XL → CPSC2018 | 0.395321119672645 | `results/phase3_cross_dataset/mamba/mamba_ptbxl_to_cpsc2018.json` |
| (b) | ResNet1D | PTB-XL → CPSC2018 | 0.394695509466937 | `runs/Phase 4.1/phase3_zero_shot/resnet1d/resnet1d_ptbxl_to_cpsc2018.json` |
| (b) | GRU | PTB-XL → Chapman-Shaoxing | 0.308386863758814 | `results/phase3_cross_dataset/gru/gru_ptbxl_to_chapman_shaoxing.json` |
| (b) | Mamba | PTB-XL → Chapman-Shaoxing | 0.314820564204427 | `results/phase3_cross_dataset/mamba/mamba_ptbxl_to_chapman_shaoxing.json` |
| (b) | ResNet1D | PTB-XL → Chapman-Shaoxing | 0.302996851077468 | `runs/Phase 4.1/phase3_zero_shot/resnet1d/resnet1d_ptbxl_to_chapman_shaoxing.json` |
| (b) | GRU | CPSC2018 → PTB-XL | 0.35865908668916 | `results/phase3_cross_dataset/gru/gru_cpsc2018_to_ptbxl.json` |
| (b) | Mamba | CPSC2018 → PTB-XL | 0.361036227598697 | `results/phase3_cross_dataset/mamba/mamba_cpsc2018_to_ptbxl.json` |
| (b) | ResNet1D | CPSC2018 → PTB-XL | 0.324002024150218 | `runs/Phase 4.1/phase3_zero_shot/resnet1d/resnet1d_cpsc2018_to_ptbxl.json` |
| (b) | GRU | CPSC2018 → Chapman-Shaoxing | 0.26668474309307 | `results/phase3_cross_dataset/gru/gru_cpsc2018_to_chapman_shaoxing.json` |
| (b) | Mamba | CPSC2018 → Chapman-Shaoxing | 0.22614719118983 | `results/phase3_cross_dataset/mamba/mamba_cpsc2018_to_chapman_shaoxing.json` |
| (b) | ResNet1D | CPSC2018 → Chapman-Shaoxing | 0.299163040455982 | `runs/Phase 4.1/phase3_zero_shot/resnet1d/resnet1d_cpsc2018_to_chapman_shaoxing.json` |
| (b) | GRU | Chapman-Shaoxing → PTB-XL | 0.337892534313787 | `results/phase3_cross_dataset/gru/gru_chapman_shaoxing_to_ptbxl.json` |
| (b) | Mamba | Chapman-Shaoxing → PTB-XL | 0.387010734261977 | `results/phase3_cross_dataset/mamba/mamba_chapman_shaoxing_to_ptbxl.json` |
| (b) | ResNet1D | Chapman-Shaoxing → PTB-XL | 0.354525716990136 | `runs/Phase 4.1/phase3_zero_shot/resnet1d/resnet1d_chapman_shaoxing_to_ptbxl.json` |
| (b) | GRU | Chapman-Shaoxing → CPSC2018 | 0.335695062240496 | `results/phase3_cross_dataset/gru/gru_chapman_shaoxing_to_cpsc2018.json` |
| (b) | Mamba | Chapman-Shaoxing → CPSC2018 | 0.359960549765735 | `results/phase3_cross_dataset/mamba/mamba_chapman_shaoxing_to_cpsc2018.json` |
| (b) | ResNet1D | Chapman-Shaoxing → CPSC2018 | 0.343972899280032 | `runs/Phase 4.1/phase3_zero_shot/resnet1d/resnet1d_chapman_shaoxing_to_cpsc2018.json` |
| (c) | GRU | PTB-XL → CPSC2018 | 0.584836744222486 | `runs/phase4/ptbxl_to_cpsc2018/gru/frac_100/seed_42/test_metrics.json` |
| (c) | Mamba | PTB-XL → CPSC2018 | 0.519487138040938 | `runs/phase4/ptbxl_to_cpsc2018/mamba/frac_100/seed_42/test_metrics.json` |
| (c) | ResNet1D | PTB-XL → CPSC2018 | 0.568776318903743 | `runs/Phase 4.1/resnet1d_phase4/ptbxl_to_cpsc2018/resnet1d/frac_100/seed_42/test_metrics.json` |
| (c) | GRU | PTB-XL → Chapman-Shaoxing | 0.522519903734118 | `runs/phase4/ptbxl_to_chapman_shaoxing/gru/frac_100/seed_42/test_metrics.json` |
| (c) | Mamba | PTB-XL → Chapman-Shaoxing | 0.519295115961741 | `runs/phase4/ptbxl_to_chapman_shaoxing/mamba/frac_100/seed_42/test_metrics.json` |
| (c) | ResNet1D | PTB-XL → Chapman-Shaoxing | 0.547005692241748 | `runs/Phase 4.1/resnet1d_phase4/ptbxl_to_chapman_shaoxing/resnet1d/frac_100/seed_42/test_metrics.json` |
| (c) | GRU | CPSC2018 → PTB-XL | 0.578893485403693 | `runs/phase4/cpsc2018_to_ptbxl/gru/frac_100/seed_42/test_metrics.json` |
| (c) | Mamba | CPSC2018 → PTB-XL | 0.596587734641525 | `runs/phase4/cpsc2018_to_ptbxl/mamba/frac_100/seed_42/test_metrics.json` |
| (c) | ResNet1D | CPSC2018 → PTB-XL | 0.585418918532688 | `runs/Phase 4.1/resnet1d_phase4/cpsc2018_to_ptbxl/resnet1d/frac_100/seed_42/test_metrics.json` |
| (c) | GRU | CPSC2018 → Chapman-Shaoxing | 0.547727320148682 | `runs/phase4/cpsc2018_to_chapman_shaoxing/gru/frac_100/seed_42/test_metrics.json` |
| (c) | Mamba | CPSC2018 → Chapman-Shaoxing | 0.537604939337225 | `runs/phase4/cpsc2018_to_chapman_shaoxing/mamba/frac_100/seed_42/test_metrics.json` |
| (c) | ResNet1D | CPSC2018 → Chapman-Shaoxing | 0.577412463706261 | `runs/Phase 4.1/resnet1d_phase4/cpsc2018_to_chapman_shaoxing/resnet1d/frac_100/seed_42/test_metrics.json` |
| (c) | GRU | Chapman-Shaoxing → PTB-XL | 0.559355586210309 | `runs/phase4/chapman_shaoxing_to_ptbxl/gru/frac_100/seed_42/test_metrics.json` |
| (c) | Mamba | Chapman-Shaoxing → PTB-XL | 0.627879257883257 | `runs/phase4/chapman_shaoxing_to_ptbxl/mamba/frac_100/seed_42/test_metrics.json` |
| (c) | ResNet1D | Chapman-Shaoxing → PTB-XL | 0.598884991934728 | `runs/Phase 4.1/resnet1d_phase4/chapman_shaoxing_to_ptbxl/resnet1d/frac_100/seed_42/test_metrics.json` |
| (c) | GRU | Chapman-Shaoxing → CPSC2018 | 0.590669544408779 | `runs/phase4/chapman_shaoxing_to_cpsc2018/gru/frac_100/seed_42/test_metrics.json` |
| (c) | Mamba | Chapman-Shaoxing → CPSC2018 | 0.558237411402286 | `runs/phase4/chapman_shaoxing_to_cpsc2018/mamba/frac_100/seed_42/test_metrics.json` |
| (c) | ResNet1D | Chapman-Shaoxing → CPSC2018 | 0.553655518136446 | `runs/Phase 4.1/resnet1d_phase4/chapman_shaoxing_to_cpsc2018/resnet1d/frac_100/seed_42/test_metrics.json` |

</details>
