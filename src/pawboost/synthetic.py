"""Write a tiny synthetic copy of the starter data, with the same schema.

Used by the tests and for smoke-testing notebooks without the 3.5 GB download.
Run: ``uv run python -m pawboost.synthetic /tmp/pawboost-fake-data``
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from pawboost.data import ADOPTION_DIR, PAWPULARITY_DIR, PAWPULARITY_FLAGS


def _adoption(n: int, rng: np.random.Generator, with_target: bool) -> pd.DataFrame:
    words = ["friendly", "playful", "kitten", "puppy", "vaccinated", "loves", "home", "rescue"]
    df = pd.DataFrame({
        "Type": rng.integers(1, 3, n),
        "Name": np.where(rng.random(n) < 0.1, None, [f"Pet{i}" for i in range(n)]),
        "Age": rng.integers(0, 60, n),
        "Breed1": rng.integers(0, 10, n),
        "Breed2": rng.integers(0, 10, n),
        "Gender": rng.integers(1, 4, n),
        "Color1": rng.integers(1, 8, n),
        "Color2": rng.integers(0, 8, n),
        "Color3": rng.integers(0, 8, n),
        "MaturitySize": rng.integers(1, 5, n),
        "FurLength": rng.integers(1, 4, n),
        "Vaccinated": rng.integers(1, 4, n),
        "Dewormed": rng.integers(1, 4, n),
        "Sterilized": rng.integers(1, 4, n),
        "Health": rng.integers(1, 4, n),
        "Quantity": rng.integers(1, 4, n),
        "Fee": np.where(rng.random(n) < 0.8, 0, rng.integers(50, 500, n)),
        "State": rng.choice([41326, 41401, 41327], n),
        "RescuerID": [f"r{k}" for k in rng.integers(0, max(n // 5, 1), n)],
        "VideoAmt": rng.integers(0, 2, n),
        "Description": [" ".join(rng.choice(words, rng.integers(0, 40))) for _ in range(n)],
        "PetID": [f"p{i:05d}" for i in range(n)],
        "PhotoAmt": rng.integers(0, 10, n).astype(float),
    })
    if with_target:
        df["AdoptionSpeed"] = np.clip(4 - df["PhotoAmt"] // 3 + rng.integers(-1, 2, n), 0, 4)
    return df


def _write_json_metadata(adopt: Path, train: pd.DataFrame, rng: np.random.Generator) -> None:
    """Sentiment and Vision JSON for most pets, in the same shape Google's APIs return."""
    import json

    sent_dir, meta_dir = adopt / "train_sentiment", adopt / "train_metadata"
    sent_dir.mkdir(exist_ok=True)
    meta_dir.mkdir(exist_ok=True)
    for pid, photos in zip(train["PetID"], train["PhotoAmt"].astype(int)):
        if rng.random() < 0.9:
            sents = [{"sentiment": {"score": float(rng.uniform(-1, 1)), "magnitude": float(rng.uniform(0, 1))}}
                     for _ in range(rng.integers(1, 5))]
            doc = {"documentSentiment": {"score": float(rng.uniform(-1, 1)), "magnitude": float(rng.uniform(0, 4))},
                   "sentences": sents, "language": "en"}
            (sent_dir / f"{pid}.json").write_text(json.dumps(doc))
        for n in range(1, min(photos, 3) + 1):
            doc = {
                "labelAnnotations": [{"description": d, "score": float(rng.uniform(0.5, 1))}
                                     for d in ("dog", "mammal", "snout")[: rng.integers(1, 4)]],
                "cropHintsAnnotation": {"cropHints": [{"confidence": float(rng.uniform(0.3, 1)),
                                                       "importanceFraction": float(rng.uniform(0.5, 1))}]},
                "imagePropertiesAnnotation": {"dominantColors": {"colors": [
                    {"pixelFraction": float(rng.uniform(0, 0.5))} for _ in range(3)]}},
            }
            (meta_dir / f"{pid}-{n}.json").write_text(json.dumps(doc))


def write_synthetic(root: Path, n: int = 300, seed: int = 0) -> Path:
    """Create ``root`` with both dataset folders and return it."""
    rng = np.random.default_rng(seed)
    adopt = root / ADOPTION_DIR
    (adopt / "train").mkdir(parents=True, exist_ok=True)
    (adopt / "test").mkdir(parents=True, exist_ok=True)
    _adoption(n, rng, True).to_csv(adopt / "train" / "train.csv", index=False)
    _adoption(n // 3, rng, False).to_csv(adopt / "test" / "test.csv", index=False)
    _write_json_metadata(adopt, pd.read_csv(adopt / "train" / "train.csv"), rng)
    pd.DataFrame({"BreedID": range(10), "Type": 1, "BreedName": [f"Breed{i}" for i in range(10)]}
                 ).to_csv(adopt / "breed_labels.csv", index=False)
    pd.DataFrame({"ColorID": range(1, 8), "ColorName": [f"Color{i}" for i in range(1, 8)]}
                 ).to_csv(adopt / "color_labels.csv", index=False)
    pd.DataFrame({"StateID": [41326, 41401, 41327], "StateName": ["Selangor", "Kuala Lumpur", "Penang"]}
                 ).to_csv(adopt / "state_labels.csv", index=False)

    paw = root / PAWPULARITY_DIR
    (paw / "train").mkdir(parents=True, exist_ok=True)
    flags = pd.DataFrame(rng.integers(0, 2, (n, len(PAWPULARITY_FLAGS))), columns=PAWPULARITY_FLAGS)
    flags.insert(0, "Id", [f"{i:032x}" for i in range(n)])
    flags["Pawpularity"] = np.clip(38 + 5 * flags["Eyes"] - 6 * flags["Blur"] + rng.normal(0, 20, n), 1, 100).round().astype(int)
    flags.to_csv(paw / "train.csv", index=False)
    try:
        from PIL import Image
        for i in flags["Id"]:
            Image.fromarray(rng.integers(0, 255, (64, 80, 3), dtype=np.uint8)).save(paw / "train" / f"{i}.jpg")
        train = pd.read_csv(adopt / "train" / "train.csv")
        img_dir = adopt / "train_images"
        img_dir.mkdir(exist_ok=True)
        for pid, photos in zip(train["PetID"], train["PhotoAmt"].astype(int)):
            for k in range(1, min(photos, 3) + 1):
                Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(img_dir / f"{pid}-{k}.jpg")
    except ImportError:
        pass
    return root


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/pawboost-fake-data")
    print(write_synthetic(out))
