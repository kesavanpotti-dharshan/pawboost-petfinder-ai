"""Feature engineering for the Adoption Prediction profiles."""

from __future__ import annotations

import pandas as pd

ID_AND_TEXT_COLUMNS = ["Name", "Description", "PetID", "RescuerID"]
TARGET = "AdoptionSpeed"


def adoption_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw profiles into a numeric feature table for tabular models.

    Keeps the structured columns as they are and adds simple signals that a
    rescuer controls when writing a listing (description length, photo count,
    whether the pet has a name).
    """
    out = df.drop(columns=[c for c in ID_AND_TEXT_COLUMNS + [TARGET] if c in df])
    desc = df["Description"].fillna("").astype(str)
    out["desc_chars"] = desc.str.len()
    out["desc_words"] = desc.str.split().str.len()
    out["has_name"] = df["Name"].notna().astype(int)
    out["is_free"] = (df["Fee"] == 0).astype(int)
    out["rescuer_listings"] = df.groupby("RescuerID")["PetID"].transform("count")
    return out
