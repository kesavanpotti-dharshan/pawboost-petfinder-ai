"""Evaluation metrics used by the two starter datasets."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score


def qwk(y_true, y_pred) -> float:
    """Quadratic weighted kappa, the Adoption Prediction metric."""
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error, the Pawpularity metric."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
