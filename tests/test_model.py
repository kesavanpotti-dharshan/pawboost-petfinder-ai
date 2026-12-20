import numpy as np
import pandas as pd

from pawboost.data import adoption_json_dirs, load_adoption
from pawboost.features import image_metadata_features, sentiment_features, text_svd_features
from pawboost.metrics import qwk
from pawboost.thresholds import DEFAULT_CUTS, apply_cuts, cross_fitted_classes, fit_cuts


def test_apply_cuts_matches_rounding_with_default_cuts():
    pred = np.array([-1.0, 0.4, 0.6, 1.49, 2.5001, 3.6, 9.0])
    assert apply_cuts(pred, DEFAULT_CUTS).tolist() == [0, 0, 1, 1, 3, 4, 4]


def test_fit_cuts_never_worse_than_rounding():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 5, 500)
    pred = y * 0.6 + 1.0 + rng.normal(0, 0.5, 500)  # squashed scale: rounding is poor here
    cuts = fit_cuts(pred, y)
    assert np.all(np.diff(cuts) >= 0)
    assert qwk(y, apply_cuts(pred, cuts)) >= qwk(y, apply_cuts(pred, DEFAULT_CUTS))


def test_cross_fitted_classes_cover_every_row():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 5, 100)
    pred = y + rng.normal(0, 0.7, 100)
    idx = np.arange(100)
    folds = [(np.setdiff1d(idx, idx[k::4]), idx[k::4]) for k in range(4)]
    classes, cuts = cross_fitted_classes(pred, y, folds)
    assert classes.shape == y.shape and set(classes) <= {0, 1, 2, 3, 4}
    assert len(cuts) == 4


def test_json_features_handle_missing_files(fake_data):
    train = load_adoption("train", base=fake_data)
    sent_dir, meta_dir = adoption_json_dirs("train", base=fake_data)
    ids = list(train["PetID"]) + ["does-not-exist"]
    sent = sentiment_features(ids, sent_dir)
    meta = image_metadata_features(ids, meta_dir)
    assert len(sent) == len(meta) == len(ids)
    assert sent.loc["does-not-exist"].isna().all()
    assert meta.loc["does-not-exist", "img_n_meta"] == 0
    assert sent["sent_score"].notna().mean() > 0.5


def test_text_svd_fits_on_train_only():
    tr_text = pd.Series(["happy playful puppy", "calm older cat", "playful kitten", None, "calm dog"] * 4)
    va_text = pd.Series(["brand new words only", "playful puppy"])
    tr, va = text_svd_features(tr_text, va_text, n_components=3)
    assert tr.shape[0] == 20 and va.shape == (2, tr.shape[1])
    assert np.allclose(va.iloc[0], 0)  # unseen vocabulary maps to zero
