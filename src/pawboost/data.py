"""Locate and load the PetFinder.my starter datasets.

The Kaggle download unzips into ``data/`` with two folders:
``petfinder-adoption-prediction/`` and ``petfinder-pawpularity-score/``.
Set ``PAWBOOST_DATA_DIR`` to point somewhere else (for example on Kaggle,
``/kaggle/input/petfinder-ai-fur-good``). On Kaggle the mount is found
automatically, even when it sits under ``/kaggle/input/competitions/``.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

ADOPTION_DIR = "petfinder-adoption-prediction"
PAWPULARITY_DIR = "petfinder-pawpularity-score"

PAWPULARITY_FLAGS = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]

ADOPTION_SPEED_LABELS = {
    0: "Same day",
    1: "1-7 days",
    2: "8-30 days",
    3: "31-90 days",
    4: "Not adopted (100+ days)",
}


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


KAGGLE_INPUT = Path("/kaggle/input")


def _kaggle_data_dir(root: Path = KAGGLE_INPUT) -> Path | None:
    """Find the competition mount on Kaggle, wherever Kaggle put it.

    Kaggle has mounted competition data at both ``/kaggle/input/<slug>`` and
    ``/kaggle/input/competitions/<slug>``, so search for the dataset folder.
    """
    if not root.is_dir():
        return None
    for depth in ("*", "*/*", "*/*/*"):
        hits = sorted(root.glob(f"{depth}/{ADOPTION_DIR}"))
        if hits:
            return hits[0].parent
    return None


def data_dir() -> Path:
    """Return the folder that holds both starter datasets."""
    env = os.environ.get("PAWBOOST_DATA_DIR")
    if env:
        path = Path(env).expanduser()
    else:
        path = _kaggle_data_dir() or repo_root() / "data"
    if not path.is_dir():
        raise FileNotFoundError(
            f"Data folder not found: {path}. Download it with "
            "`uv run kaggle competitions download -c petfinder-ai-fur-good -p data/` "
            "or set PAWBOOST_DATA_DIR."
        )
    return path


def _find(root: Path, name: str) -> Path:
    """Find a file by name under root, preferring the shallowest match."""
    matches = sorted(root.rglob(name), key=lambda p: (len(p.parts), str(p)))
    if not matches:
        raise FileNotFoundError(f"{name} not found under {root}")
    return matches[0]


def adoption_dir(base: Path | None = None) -> Path:
    return (base or data_dir()) / ADOPTION_DIR


def pawpularity_dir(base: Path | None = None) -> Path:
    return (base or data_dir()) / PAWPULARITY_DIR


def load_adoption(split: str = "train", base: Path | None = None) -> pd.DataFrame:
    """Load the Adoption Prediction profiles (train or test)."""
    return pd.read_csv(_find(adoption_dir(base), f"{split}.csv"))


def load_adoption_labels(base: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load the breed, color and state lookup tables."""
    root = adoption_dir(base)
    return {
        name: pd.read_csv(_find(root, f"{name}_labels.csv"))
        for name in ("breed", "color", "state")
    }


def load_pawpularity(split: str = "train", base: Path | None = None) -> pd.DataFrame:
    """Load the Pawpularity photo records, with an ``image_path`` column."""
    root = pawpularity_dir(base)
    df = pd.read_csv(_find(root, f"{split}.csv"))
    image_dir = root / split
    df["image_path"] = [str(image_dir / f"{i}.jpg") for i in df["Id"]]
    return df


def adoption_json_dirs(split: str = "train", base: Path | None = None) -> tuple[Path, Path]:
    """Folders holding the sentiment and image-metadata JSON files for a split."""
    root = adoption_dir(base)

    def find_dir(name: str) -> Path:
        hits = sorted((p for p in root.rglob(name) if p.is_dir()), key=lambda p: len(p.parts))
        return hits[0] if hits else root / name

    return find_dir(f"{split}_sentiment"), find_dir(f"{split}_metadata")
