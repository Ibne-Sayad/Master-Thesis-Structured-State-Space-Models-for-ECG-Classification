# Review of assets untracked at the submission-readiness audit

The initial audit identified 67 untracked files, approximately 3.8 MiB in total. They were inspected by path, file type, size, provenance context, and a credential-pattern scan. They are scientific source/derived assets rather than caches or large checkpoint files.

| Group | Decision | Rationale |
|---|---|---|
| Chapter 4 audit scripts and JSON evidence; Chapter 4/5 evidence notes | Include lightweight records | Document checks and unresolved historical provenance; dated notes remain dated evidence. |
| Eight chapter-specific plotting scripts | Include | Reconstruct reported discussion/thesis figures from existing saved evidence. |
| Chapter 5 PDF/PNG outputs and five LaTeX tables | Include lightweight derived assets | Preserve final/presentation outputs and their original generators; no regeneration during submission preparation. |
| `thesis_results/experimental_results_analysis/` | Include and retain discussion-only designation | Five supervisor-meeting plots, original script and input validation; not automatically designated thesis figures. |
| ECG PNG/PDF and original generation script | Include lightweight figure assets | Preserve the requested current exports, including their documented differences and manual annotation limits. |
| ECG `source/JS00097.hea` and `source/JS00097.mat` | Do not stage; include in authorized evidence archive | Original calibrated recording/header are data, despite their small size. The script requires them for regeneration. |

Thus 65 of the initial 67 files are candidates for the lightweight source commit; the two original ECG data files are excluded from Git. Newly authored submission utilities, optional figure requirements, updated README, and small generated inventory/validation records are additional reviewed changes. No models, training algorithms, source results, configurations of past runs, datasets, checkpoints, logs, or existing figures are changed.

`submission/source_review.csv` provides a file-level build-time review. After adding an ignore rule, the two ECG source files no longer appear in Git's untracked listing, but they remain explicitly selected into the evidence archive. The archive inventory also records data excluded from Git.

Existing architecture-search checkpoints already in Git history are not untracked additions and are left unchanged. A future Git-storage migration would require a separate decision; no history rewrite is performed here.
