import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")
pytest.importorskip("onnxruntime")

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from pawboost.data import load_pawpularity
from pawboost.vision import (
    build_backbone,
    build_score_model,
    check_onnx,
    export_onnx,
    extract_embeddings,
    load_image,
)

TINY = "mobilenetv3_small_050"  # random weights in tests: no download needed
SIZE = 64


@pytest.fixture(scope="module")
def tiny_backbone():
    return build_backbone(TINY, pretrained=False)


def test_extract_embeddings_shape(fake_data, tiny_backbone):
    model, mean, std = tiny_backbone
    paths = load_pawpularity(base=fake_data)["image_path"].head(10)
    emb, sec = extract_embeddings(model, paths, mean, std, image_size=SIZE, batch_size=4, device="cpu")
    assert emb.shape[0] == 10 and emb.ndim == 2 and np.isfinite(emb).all()
    assert sec > 0


def test_score_model_matches_sklearn_pipeline(fake_data, tiny_backbone):
    model, mean, std = tiny_backbone
    df = load_pawpularity(base=fake_data).head(40)
    emb, _ = extract_embeddings(model, df["image_path"], mean, std, image_size=SIZE, batch_size=8,
                                device="cpu", flip_tta=False)
    scaler = StandardScaler().fit(emb)
    ridge = Ridge(alpha=10.0).fit(scaler.transform(emb), df["Pawpularity"])
    expected = np.clip(ridge.predict(scaler.transform(emb[:5])), 1, 100)

    score_model = build_score_model(model, mean, std, scaler, ridge)
    pixels = np.stack([load_image(p, SIZE) for p in df["image_path"].head(5)]).transpose(0, 3, 1, 2)
    with torch.inference_mode():
        got = score_model(torch.from_numpy(pixels.astype(np.float32))).numpy()
    assert np.allclose(got, expected, atol=1e-3)


def test_onnx_export_matches_pytorch(fake_data, tiny_backbone, tmp_path):
    model, mean, std = tiny_backbone
    df = load_pawpularity(base=fake_data).head(20)
    emb, _ = extract_embeddings(model, df["image_path"], mean, std, image_size=SIZE, device="cpu")
    scaler = StandardScaler().fit(emb)
    ridge = Ridge(alpha=1.0).fit(scaler.transform(emb), df["Pawpularity"])
    score_model = build_score_model(model, mean, std, scaler, ridge)

    path = export_onnx(score_model, tmp_path / "paw.onnx", image_size=SIZE)
    pixels = np.stack([load_image(p, SIZE) for p in df["image_path"].head(3)]).transpose(0, 3, 1, 2)
    report = check_onnx(score_model, path, pixels)
    assert report["max_abs_diff"] < 1e-3
    assert report["size_mb"] > 0
