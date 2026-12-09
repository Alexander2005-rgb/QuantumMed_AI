"""Participant-Level MRI Benchmarking with 2,000 Bootstrap Resamples (Phase 9.8)."""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_resamples: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    """Compute point estimate and 95% percentile bootstrap confidence interval."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = float(metric_fn(y_true, y_prob))
    scores = []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        scores.append(float(metric_fn(yt, yp)))

    if not scores:
        return point, float("nan"), float("nan")

    low = float(np.percentile(scores, 100 * (alpha / 2.0)))
    high = float(np.percentile(scores, 100 * (1.0 - alpha / 2.0)))
    return point, low, high


def evaluate_mri_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    n_resamples: int = 2000,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Evaluate MRI model probabilities with 2,000 bootstrap CIs on participant-level test set."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    metrics = {
        "roc_auc": lambda yt, yp: roc_auc_score(yt, yp),
        "accuracy": lambda yt, yp: accuracy_score(yt, (yp >= threshold).astype(int)),
        "f1": lambda yt, yp: f1_score(yt, (yp >= threshold).astype(int), zero_division=0),
        "precision": lambda yt, yp: precision_score(yt, (yp >= threshold).astype(int), zero_division=0),
        "recall": lambda yt, yp: recall_score(yt, (yp >= threshold).astype(int), zero_division=0),
    }

    report: Dict[str, Dict[str, float]] = {}
    for name, fn in metrics.items():
        pt, lo, hi = bootstrap_metric_ci(y_true, y_prob, fn, n_resamples=n_resamples, seed=seed)
        report[name] = {"estimate": pt, "ci_95_low": lo, "ci_95_high": hi}
    return report
