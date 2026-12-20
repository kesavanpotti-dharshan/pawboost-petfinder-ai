"""Feature engineering for the Adoption Prediction profiles."""

from __future__ import annotations

import numpy as np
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


# --- Google NLP sentiment and Vision metadata shipped with the dataset -------------------------
# train_sentiment/<PetID>.json: Google Natural Language output for the description.
# train_metadata/<PetID>-<n>.json: Google Vision output for photo n of that pet.

def _read_json(path):
    import json

    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def sentiment_features(pet_ids, sentiment_dir) -> pd.DataFrame:
    """Document sentiment score/magnitude and sentence stats per pet (NaN when missing)."""
    from pathlib import Path

    rows = []
    for pid in pet_ids:
        doc = _read_json(Path(sentiment_dir) / f"{pid}.json") or {}
        ds = doc.get("documentSentiment", {})
        sents = [s.get("sentiment", {}).get("score", 0.0) for s in doc.get("sentences", [])]
        rows.append({
            "sent_score": ds.get("score"),
            "sent_magnitude": ds.get("magnitude"),
            "sent_n_sentences": len(sents) if doc else None,
            "sent_min_sentence": min(sents) if sents else None,
            "sent_language_en": float(doc.get("language") == "en") if doc else None,
        })
    return pd.DataFrame(rows, index=pd.Index(pet_ids, name="PetID")).astype(float)


def image_metadata_features(pet_ids, metadata_dir, max_photos: int = 3) -> pd.DataFrame:
    """Vision-API signals for the first photos of each pet, averaged (NaN when missing).

    Uses label confidence, crop-hint confidence and importance, and how much of
    the photo the dominant colour covers. The first photo matters most because
    it is the thumbnail people see.
    """
    from pathlib import Path

    rows = []
    for pid in pet_ids:
        feats = []
        for n in range(1, max_photos + 1):
            doc = _read_json(Path(metadata_dir) / f"{pid}-{n}.json")
            if doc is None:
                break
            labels = doc.get("labelAnnotations", [])
            crop = (doc.get("cropHintsAnnotation", {}).get("cropHints") or [{}])[0]
            colors = doc.get("imagePropertiesAnnotation", {}).get("dominantColors", {}).get("colors", [])
            feats.append({
                "img_label_top": labels[0].get("score") if labels else 0.0,
                "img_label_mean": float(np.mean([lab.get("score", 0.0) for lab in labels])) if labels else 0.0,
                "img_n_labels": len(labels),
                "img_crop_conf": crop.get("confidence"),
                "img_crop_importance": crop.get("importanceFraction"),
                "img_dominant_frac": max((c.get("pixelFraction", 0.0) for c in colors), default=None),
            })
        row = pd.DataFrame(feats).astype(float).mean().to_dict() if feats else {}
        row["img_n_meta"] = len(feats)
        rows.append(row)
    cols = ["img_label_top", "img_label_mean", "img_n_labels", "img_crop_conf",
            "img_crop_importance", "img_dominant_frac", "img_n_meta"]
    return pd.DataFrame(rows, index=pd.Index(pet_ids, name="PetID")).reindex(columns=cols).astype(float)


def text_svd_features(train_text, valid_text, n_components: int = 16, seed: int = 0):
    """TF-IDF on descriptions, compressed with SVD. Fitted on the training fold only.

    Returns (train_features, valid_features) as DataFrames with columns txt_0..txt_k.
    Fitting inside each fold keeps vocabulary statistics from the validation rows
    out of training.
    """
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    clean = lambda s: pd.Series(s).fillna("").astype(str).tolist()
    tfidf = TfidfVectorizer(min_df=2, max_features=20000, ngram_range=(1, 2), sublinear_tf=True,
                            strip_accents="unicode")
    xtr = tfidf.fit_transform(clean(train_text))
    k = max(1, min(n_components, xtr.shape[1] - 1))
    svd = TruncatedSVD(n_components=k, random_state=seed)
    cols = [f"txt_{i}" for i in range(k)]
    tr = pd.DataFrame(svd.fit_transform(xtr), columns=cols)
    va = pd.DataFrame(svd.transform(tfidf.transform(clean(valid_text))), columns=cols)
    return tr, va
