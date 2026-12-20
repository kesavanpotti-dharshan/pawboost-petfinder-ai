import numpy as np

from pawboost.data import load_adoption, load_adoption_labels, load_pawpularity
from pawboost.features import adoption_features
from pawboost.metrics import qwk, rmse


def test_load_adoption_finds_nested_csv(fake_data):
    train = load_adoption("train", base=fake_data)
    test = load_adoption("test", base=fake_data)
    assert "AdoptionSpeed" in train and "AdoptionSpeed" not in test
    assert set(load_adoption_labels(base=fake_data)) == {"breed", "color", "state"}


def test_load_pawpularity_adds_image_paths(fake_data):
    df = load_pawpularity(base=fake_data)
    assert df["image_path"].str.endswith(".jpg").all()
    assert df["Pawpularity"].between(1, 100).all()


def test_adoption_features_are_numeric_and_drop_target(fake_data):
    feats = adoption_features(load_adoption("train", base=fake_data))
    assert "AdoptionSpeed" not in feats and "Description" not in feats
    assert all(np.issubdtype(t, np.number) for t in feats.dtypes)
    assert {"desc_words", "has_name", "rescuer_listings"} <= set(feats.columns)


def test_metrics():
    assert qwk([0, 1, 2, 3, 4], [0, 1, 2, 3, 4]) == 1.0
    assert rmse([1, 2, 3], [1, 2, 3]) == 0.0
    assert abs(rmse([0, 0], [3, 4]) - np.sqrt(12.5)) < 1e-9


def test_kaggle_data_dir_finds_nested_mount(tmp_path):
    from pawboost.data import ADOPTION_DIR, _kaggle_data_dir

    (tmp_path / "competitions" / "petfinder-ai-fur-good" / ADOPTION_DIR).mkdir(parents=True)
    assert _kaggle_data_dir(tmp_path) == tmp_path / "competitions" / "petfinder-ai-fur-good"
    assert _kaggle_data_dir(tmp_path / "missing") is None
