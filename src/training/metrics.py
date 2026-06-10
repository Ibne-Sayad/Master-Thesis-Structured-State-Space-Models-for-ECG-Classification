"""Metrics for multi-label ECG classification."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def multilabel_metrics(y_true: np.ndarray, logits: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    probabilities = 1.0 / (1.0 + np.exp(-logits))
    predictions = (probabilities >= threshold).astype(int)

    metrics: dict[str, float] = {
        "macro_f1": float(f1_score(y_true, predictions, average="macro", zero_division=0)),
        "micro_f1": float(f1_score(y_true, predictions, average="micro", zero_division=0)),
    }

    auroc_scores = []
    auprc_scores = []
    for class_index in range(y_true.shape[1]):
        class_true = y_true[:, class_index]
        class_prob = probabilities[:, class_index]
        if len(np.unique(class_true)) == 2:
            auroc_scores.append(roc_auc_score(class_true, class_prob))
        if class_true.sum() > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                auprc_scores.append(average_precision_score(class_true, class_prob))

    metrics["macro_auroc"] = float(np.mean(auroc_scores)) if auroc_scores else float("nan")
    metrics["macro_auprc"] = float(np.mean(auprc_scores)) if auprc_scores else float("nan")

    return metrics
