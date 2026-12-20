"""Turn continuous predictions into adoption-speed classes with tuned cut-offs.

QWK rewards getting the order right, so the usual trick is to train a
regressor and then choose the four cut-offs between classes 0-4 that maximise
QWK, instead of plain rounding at 0.5, 1.5, 2.5 and 3.5.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from pawboost.metrics import qwk

DEFAULT_CUTS = np.array([0.5, 1.5, 2.5, 3.5])


def apply_cuts(pred, cuts) -> np.ndarray:
    """Map continuous predictions to classes 0..len(cuts)."""
    return np.searchsorted(np.sort(np.asarray(cuts)), np.asarray(pred, float)).astype(int)


def fit_cuts(pred, y, init=DEFAULT_CUTS) -> np.ndarray:
    """Find cut-offs that maximise QWK on (pred, y), starting from plain rounding."""
    pred, y = np.asarray(pred, float), np.asarray(y, int)
    res = minimize(lambda c: -qwk(y, apply_cuts(pred, c)), np.asarray(init, float),
                   method="Nelder-Mead", options={"xatol": 1e-3, "maxiter": 2000})
    best = np.sort(res.x)
    return best if qwk(y, apply_cuts(pred, best)) >= qwk(y, apply_cuts(pred, init)) else np.asarray(init)


def cross_fitted_classes(oof_pred, y, folds) -> tuple[np.ndarray, list[np.ndarray]]:
    """Honest thresholding: cut-offs for each fold are fitted on the *other* folds only.

    ``folds`` is a list of (train_idx, valid_idx) pairs, the same split used to
    make the out-of-fold predictions. Fitting cut-offs on all OOF rows and then
    scoring on those same rows would overstate QWK.
    """
    oof_pred, y = np.asarray(oof_pred, float), np.asarray(y, int)
    classes = np.zeros(len(y), dtype=int)
    all_cuts = []
    for tr, va in folds:
        cuts = fit_cuts(oof_pred[tr], y[tr])
        classes[va] = apply_cuts(oof_pred[va], cuts)
        all_cuts.append(cuts)
    return classes, all_cuts
