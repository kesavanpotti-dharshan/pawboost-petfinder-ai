import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

from pawboost.data import load_adoption
from pawboost.photo_score import (
    PHOTO_SCORE_COLUMNS,
    PhotoScorer,
    adoption_image_dir,
    adoption_photo_scores,
    cached_adoption_photo_scores,
)

SIZE = 32


class _MeanBrightness(torch.nn.Module):
    """Stand-in for the real model: score = mean pixel value / 255 * 100."""

    def forward(self, pixels):
        return pixels.mean(dim=(1, 2, 3)) / 255 * 100


@pytest.fixture(scope="module")
def tiny_onnx(tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "pawpularity.onnx"
    torch.onnx.export(_MeanBrightness(), torch.rand(1, 3, SIZE, SIZE) * 255, str(path),
                      input_names=["pixels"], output_names=["score"],
                      dynamic_axes={"pixels": {0: "batch"}, "score": {0: "batch"}}, opset_version=17, dynamo=False)
    return path


def test_scorer_matches_reference(tiny_onnx):
    scorer = PhotoScorer(tiny_onnx, image_size=SIZE)
    imgs = np.stack([np.zeros((SIZE, SIZE, 3), np.uint8), np.full((SIZE, SIZE, 3), 255, np.uint8)])
    np.testing.assert_allclose(scorer.score_arrays(imgs), [0.0, 100.0], atol=1e-3)


def test_adoption_photo_scores(fake_data, tiny_onnx):
    adopt = load_adoption("train", fake_data)
    img_dir = adoption_image_dir("train", fake_data)
    assert img_dir.is_dir()
    scorer = PhotoScorer(tiny_onnx, image_size=SIZE)
    df = adoption_photo_scores(adopt["PetID"], img_dir, scorer, batch_size=16)

    assert list(df.columns) == PHOTO_SCORE_COLUMNS and len(df) == len(adopt)
    expected_n = np.minimum(adopt["PhotoAmt"].astype(int), 3).to_numpy()
    np.testing.assert_array_equal(df["photo_n_scored"], expected_n)
    has = expected_n > 0
    assert df.loc[~has, "photo_score_first"].isna().all()
    assert df.loc[has, "photo_score_first"].between(0, 100).all()
    assert (df.loc[has, "photo_score_max"] >= df.loc[has, "photo_score_mean"] - 1e-9).all()


def test_cache_round_trip(fake_data, tiny_onnx, tmp_path):
    adopt = load_adoption("train", fake_data).head(20)
    img_dir = adoption_image_dir("train", fake_data)
    cache = tmp_path / "scores.csv"
    first = cached_adoption_photo_scores(adopt["PetID"], img_dir, cache,
                                         scorer_factory=lambda: PhotoScorer(tiny_onnx, image_size=SIZE))
    assert cache.exists()

    def boom():
        raise AssertionError("should read the cache, not rescore")

    second = cached_adoption_photo_scores(adopt["PetID"], img_dir, cache, scorer_factory=boom)
    pd.testing.assert_frame_equal(first, second, check_dtype=False)
