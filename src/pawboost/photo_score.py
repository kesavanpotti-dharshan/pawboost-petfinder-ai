"""Score adoption-listing photos with the exported Pawpularity ONNX model.

The Pawpularity model was trained on a different dataset (the Pawpularity photos), never on
adoption outcomes, so its score can be computed once for every listing and used as a feature
inside cross-validation without leaking the adoption target.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from pawboost.data import adoption_dir, repo_root
from pawboost.vision import load_image

PHOTO_SCORE_COLUMNS = ["photo_score_first", "photo_score_mean", "photo_score_max", "photo_n_scored"]


def default_model_path() -> Path:
    return repo_root() / "models" / "pawpularity.onnx"


def adoption_image_dir(split: str = "train", base: Path | None = None) -> Path:
    """Folder holding ``<PetID>-<n>.jpg`` photos for a split (may not exist)."""
    root = adoption_dir(base)
    name = f"{split}_images"
    hits = sorted((p for p in root.rglob(name) if p.is_dir()), key=lambda p: len(p.parts))
    return hits[0] if hits else root / name


class PhotoScorer:
    """Runs ``pawpularity.onnx`` on photo files. Input contract is read from the metadata file."""

    def __init__(self, model_path: Path | str | None = None, image_size: int | None = None):
        import onnxruntime as ort

        self.model_path = Path(model_path or default_model_path())
        if image_size is None:
            meta = self.model_path.with_name("pawpularity_meta.json")
            image_size = json.loads(meta.read_text())["image_size"] if meta.exists() else 224
        self.image_size = int(image_size)
        self.session = ort.InferenceSession(str(self.model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def score_arrays(self, images: np.ndarray) -> np.ndarray:
        """images: (N, H, W, 3) uint8 at image_size -> (N,) scores."""
        x = np.ascontiguousarray(images.transpose(0, 3, 1, 2), dtype=np.float32)
        return self.session.run(None, {self.input_name: x})[0].astype(float)

    def score_paths(self, paths, batch_size: int = 32) -> np.ndarray:
        paths = list(paths)
        out = np.empty(len(paths))
        for start in range(0, len(paths), batch_size):
            chunk = paths[start:start + batch_size]
            imgs = np.stack([load_image(p, self.image_size) for p in chunk])
            out[start:start + len(chunk)] = self.score_arrays(imgs)
        return out


def adoption_photo_scores(pet_ids, image_dir, scorer: PhotoScorer, max_photos: int = 3,
                          batch_size: int = 32, progress: bool = False) -> pd.DataFrame:
    """Score each pet's first ``max_photos`` photos; NaN for pets without photos.

    Columns: photo_score_first (the thumbnail), photo_score_mean, photo_score_max, photo_n_scored.
    """
    image_dir = Path(image_dir)
    pet_ids = list(pet_ids)
    jobs = []  # (pet index, photo number, path)
    for i, pid in enumerate(pet_ids):
        for n in range(1, max_photos + 1):
            p = image_dir / f"{pid}-{n}.jpg"
            if not p.exists():
                break
            jobs.append((i, n, p))

    scores = np.full((len(pet_ids), max_photos), np.nan)
    step = max(batch_size * 50, 1)
    for start in range(0, len(jobs), step):
        chunk = jobs[start:start + step]
        vals = scorer.score_paths([p for _, _, p in chunk], batch_size=batch_size)
        for (i, n, _), v in zip(chunk, vals):
            scores[i, n - 1] = v
        if progress:
            print(f"  scored {min(start + step, len(jobs)):,} / {len(jobs):,} photos", flush=True)

    n_scored = (~np.isnan(scores)).sum(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN rows (no photos) give NaN, as intended
        mean, mx = np.nanmean(scores, axis=1), np.nanmax(scores, axis=1)
    return pd.DataFrame({
        "photo_score_first": scores[:, 0], "photo_score_mean": mean,
        "photo_score_max": mx, "photo_n_scored": n_scored,
    })


def cached_adoption_photo_scores(pet_ids, image_dir, cache_path, scorer_factory=PhotoScorer,
                                 **kwargs) -> pd.DataFrame:
    """Like ``adoption_photo_scores`` but reads/writes a CSV cache keyed by PetID."""
    cache_path = Path(cache_path)
    pet_ids = list(pet_ids)
    if cache_path.exists():
        cached = pd.read_csv(cache_path).set_index("PetID")
        if set(pet_ids) <= set(cached.index):
            return cached.loc[pet_ids, PHOTO_SCORE_COLUMNS].reset_index(drop=True)
    df = adoption_photo_scores(pet_ids, image_dir, scorer_factory(), **kwargs)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    df.assign(PetID=pet_ids)[["PetID", *PHOTO_SCORE_COLUMNS]].to_csv(cache_path, index=False)
    return df
