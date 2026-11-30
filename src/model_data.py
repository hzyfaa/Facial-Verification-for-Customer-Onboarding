"""
Shared model input and output: the pair features every model trains on,
and the standard file each model saves its scores to.

Mainly made to help maintain consistency throughout project.

Use in a model notebook.
    e.g., for logistic regression:
    from src.model_data import load_pair_features, save_predictions

    X_train, y_train = load_pair_features("train")
    X_val, y_val = load_pair_features("val")
    ...
    save_predictions("logreg", "val", model.predict_proba(X_val)[:, 1])

Input:  data/embeddings/embeddings.npy, data/embeddings/pairs_{train,val,test}.csv
Output: results/predictions/<model>_<split>.csv
        columns: idx_a, idx_b, same, score
        (
         rows in the same order as pairs_<split>.csv,
         score = higher means more likely the same person
         )

Every model uses the same features (absolute difference of the two embeddings),
so results can be compared fairly.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    EMBEDDINGS_FILE,
    MODEL_NAMES,
    PAIRS_FILES,
    PREDICTION_SPLITS,
    PREDICTIONS_DIR,
    ROOT_DIR,
    SPLITS,
)

PREDICTION_COLUMNS = ["idx_a", "idx_b", "same", "score"]


def _check_choice(name: str, value: str, allowed: tuple) -> None:
    """Raise a ValueError if value is not one of the allowed options."""
    if value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}. Got {value!r} instead.")


def load_embeddings() -> np.ndarray:
    """
    Read embeddings.npy:
    one 512-value row per image, in the same order as faces_clean.csv.
    """
    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(
            f"{EMBEDDINGS_FILE.relative_to(ROOT_DIR)} not found. "
            "Run: python -m src.feature_extraction, "
            "or unpack shared data (refer to README)."
        )
    return np.load(EMBEDDINGS_FILE)


def load_pairs(split: str) -> pd.DataFrame:
    """Read the pair file for one split (columns idx_a, idx_b, same)."""
    _check_choice("split", split, SPLITS)
    path = PAIRS_FILES[split]
    if not path.exists():
        raise FileNotFoundError(
            f"{path.relative_to(ROOT_DIR)} not found. "
            "Run: python -m src.pair_construction, "
            "or unpack the shared data (see README)."
        )
    return pd.read_csv(path)


def pair_features(
    pairs: pd.DataFrame, embeddings: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    Turn pairs into model inputs.

    X: absolute difference between the two images' embeddings, one row per pair.
    y: 1 if both images show the same person, 0 if different people.
    """
    embedding_a = embeddings[pairs["idx_a"].to_numpy()]
    embedding_b = embeddings[pairs["idx_b"].to_numpy()]

    X = np.abs(embedding_a - embedding_b)
    y = pairs["same"].to_numpy()
    return X, y


def load_pair_features(split: str) -> tuple[np.ndarray, np.ndarray]:
    """Load the features X and labels y for one split, ready for a model."""
    return pair_features(load_pairs(split), load_embeddings())


def predictions_path(model_name: str, split: str) -> Path:
    """Where one model's scores for one split are saved."""
    _check_choice("model_name", model_name, MODEL_NAMES)
    _check_choice("split", split, PREDICTION_SPLITS)
    return PREDICTIONS_DIR / f"{model_name}_{split}.csv"


def save_predictions(model_name: str, split: str, scores) -> Path:
    """
    Save one model's scores for one split in the standard format.

    scores: one value per pair, in the same order as the split's pair file.
            Higher means more likely the same person,
            e.g.,
            model.predict_proba(X)[:, 1] or a cosine similarity.

    The pair columns are copied from the pair file, so rows always line up.
    An existing file for the same model and split is overwritten.
    """
    path = predictions_path(model_name, split)
    pairs = load_pairs(split)

    scores = np.asarray(scores, dtype=float)
    if scores.shape != (len(pairs),):
        hint = ""
        if scores.ndim == 2:
            hint = " For predict_proba, pass only the same-person column: [:, 1]."
        raise ValueError(
            f"Expected one score per pair, shape ({len(pairs)},). "
            f"Got {scores.shape} instead.{hint}"
        )
    if not np.isfinite(scores).all():
        raise ValueError("Scores contain missing or infinite values.")

    predictions = pairs[["idx_a", "idx_b", "same"]].copy()
    predictions["score"] = scores

    path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(path, index=False)
    return path


def load_predictions(model_name: str, split: str) -> pd.DataFrame:
    """
    Read one model's saved scores for one split.

    Columns: idx_a, idx_b, same, score
    """
    path = predictions_path(model_name, split)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.relative_to(ROOT_DIR)} not found. "
            f"Run the {model_name} notebook to save its scores first."
        )
    predictions = pd.read_csv(path)
    if list(predictions.columns) != PREDICTION_COLUMNS:
        raise ValueError(
            f"{path.name} has columns {list(predictions.columns)}, "
            f"expected {PREDICTION_COLUMNS}."
        )
    return predictions
