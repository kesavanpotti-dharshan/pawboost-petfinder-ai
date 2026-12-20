"""Photo model for Pawpularity: pretrained image embeddings + a linear head, exportable to ONNX.

Design for a browser product:
  * A pretrained backbone (from timm) turns a photo into an embedding vector.
  * A Ridge regression on those embeddings predicts Pawpularity (cheap, fast, hard to overfit).
  * ``build_score_model`` folds pixel normalisation, the backbone, feature scaling and the Ridge
    weights into ONE PyTorch module, so the exported ONNX file takes raw RGB pixels (0-255)
    and returns a score. The web app only has to resize the photo.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_backbone(name: str, pretrained: bool = True):
    """A timm model with its classifier removed, in eval mode. Returns (model, mean, std)."""
    import timm

    model = timm.create_model(name, pretrained=pretrained, num_classes=0).eval()
    cfg = getattr(model, "pretrained_cfg", {}) or {}
    mean = tuple(cfg.get("mean", IMAGENET_MEAN))
    std = tuple(cfg.get("std", IMAGENET_STD))
    return model, mean, std


def count_params(model) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def load_image(path, image_size: int) -> np.ndarray:
    """Read a photo as an HxWx3 uint8 array resized to a square (whole pet kept, no crop)."""
    from PIL import Image

    with Image.open(path) as img:
        return np.array(img.convert("RGB").resize((image_size, image_size), Image.BILINEAR))  # writable copy


class _PhotoDataset:
    def __init__(self, paths, image_size: int):
        self.paths, self.image_size = list(paths), image_size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        import torch

        arr = load_image(self.paths[i], self.image_size)
        return torch.from_numpy(arr).permute(2, 0, 1).float()  # 0-255, CHW


def make_normaliser(mean, std):
    """Pixels 0-255 -> model input, as a torch module so it can live inside the ONNX graph."""
    import torch

    class _Norm(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255.0)
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255.0)

        def forward(self, x):
            return (x - self.mean) / self.std

    return _Norm()


def extract_embeddings(backbone, paths, mean, std, image_size: int = 224, batch_size: int = 64,
                       device: str | None = None, num_workers: int = 0, flip_tta: bool = True):
    """Embed every photo. Returns (embeddings [n, d], seconds per image).

    With ``flip_tta`` the embedding is the average of the photo and its mirror image,
    a cheap way to make features more stable.
    """
    import torch

    device = device or pick_device()
    norm = make_normaliser(mean, std).to(device)
    backbone = backbone.to(device).eval()
    loader = torch.utils.data.DataLoader(_PhotoDataset(paths, image_size), batch_size=batch_size,
                                         num_workers=num_workers, shuffle=False)
    out, start = [], time.perf_counter()
    with torch.inference_mode():
        for x in loader:
            x = norm(x.to(device))
            emb = backbone(x)
            if flip_tta:
                emb = (emb + backbone(torch.flip(x, dims=[3]))) / 2
            out.append(emb.float().cpu().numpy())
    elapsed = time.perf_counter() - start
    return np.concatenate(out), elapsed / max(len(paths), 1)


def build_score_model(backbone, mean, std, scaler, ridge, clip=(1.0, 100.0)):
    """One module: raw pixels (N,3,H,W, 0-255) -> Pawpularity score (N,).

    ``scaler`` is a fitted sklearn StandardScaler and ``ridge`` a fitted Ridge/RidgeCV.
    The scaling is folded into the linear layer: w' = w / s, b' = b - sum(w * m / s).
    """
    import torch

    coef = np.asarray(ridge.coef_, dtype=np.float64).ravel()
    w = coef / scaler.scale_
    b = float(np.asarray(ridge.intercept_).ravel()[0]) - float(np.sum(coef * scaler.mean_ / scaler.scale_))

    class _Score(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = make_normaliser(mean, std)
            self.backbone = backbone.eval()
            self.head = torch.nn.Linear(len(w), 1)
            with torch.no_grad():
                self.head.weight.copy_(torch.tensor(w, dtype=torch.float32).view(1, -1))
                self.head.bias.fill_(b)
            self.lo, self.hi = clip

        def forward(self, pixels):
            score = self.head(self.backbone(self.norm(pixels))).squeeze(-1)
            return torch.clamp(score, self.lo, self.hi)

    return _Score().eval()


def export_onnx(model, path, image_size: int = 224, opset: int = 17) -> Path:
    """Export with a dynamic batch dimension. Input 'pixels' (N,3,S,S) float 0-255, output 'score'."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, image_size, image_size) * 255
    torch.onnx.export(model.cpu().eval(), dummy, str(path), input_names=["pixels"], output_names=["score"],
                      dynamic_axes={"pixels": {0: "batch"}, "score": {0: "batch"}}, opset_version=opset,
                      dynamo=False)
    return path


def check_onnx(model, path, pixels) -> dict:
    """Compare ONNX Runtime output with PyTorch on the same pixels; also time ONNX on CPU."""
    import onnxruntime as ort
    import torch

    pixels = np.asarray(pixels, dtype=np.float32)
    with torch.inference_mode():
        ref = model.cpu().eval()(torch.from_numpy(pixels)).numpy()
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    start = time.perf_counter()
    got = sess.run(["score"], {"pixels": pixels})[0]
    per_image_ms = (time.perf_counter() - start) * 1000 / len(pixels)
    return {
        "max_abs_diff": float(np.max(np.abs(ref - got))),
        "onnx_ms_per_image_cpu": round(per_image_ms, 1),
        "size_mb": round(Path(path).stat().st_size / 1e6, 1),
    }
