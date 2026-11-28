"""
Automated checks for src/model_data.py.

run (from the repository root, in .venv environment):
    python -m pytest tests/test_model_data.py -v

The first two tests use tiny made-up data, so the real data/ and results/
folders are never read or changed.

The last test checks any real saved prediction files.
One test per model and split. Files that haven't been saved yet are skipped.
"""

import numpy as np
import pandas as pd
import pytest

import src.model_data as model_data
from src.config import MODEL_NAMES, PAIRS_FILES, PREDICTION_SPLITS
from src.model_data import (
    PREDICTION_COLUMNS,
    load_predictions,
    pair_features,
    predictions_path,
    save_predictions,
)

# test data
# 4 made-up images with 3-value embeddings (real ones have 512 values)
EMBEDDINGS = np.array(
    [
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
)
# one same-person and one different-person pair
PAIRS = pd.DataFrame({"idx_a": [0, 1], "idx_b": [3, 2], "same": [1, 0]})


def test_pair_features():
    """X is the absolute difference of each pair's embeddings, y is the label."""
    X, y = pair_features(PAIRS, EMBEDDINGS)
    # pair (0, 3): identical, so no difference
    # pair (1, 2): |[0,1,0] - [1,0,0]| = [1,1,0]
    assert np.array_equal(X, [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    assert np.array_equal(y, [1, 0])


# tmp_path is a built-in pytest fixture: an empty temporary folder, deleted
# after the test. monkeypatch points model_data's file paths at tmp_path
# instead of the real repo.
def test_save_then_load_gives_same_scores(tmp_path, monkeypatch):
    """A saved file has the standard name and columns, and reads back unchanged."""
    pairs_file = tmp_path / "pairs_val.csv"
    PAIRS.to_csv(pairs_file, index=False)
    monkeypatch.setattr(model_data, "ROOT_DIR", tmp_path)
    monkeypatch.setattr(model_data, "PAIRS_FILES", {"val": pairs_file})
    monkeypatch.setattr(model_data, "PREDICTIONS_DIR", tmp_path / "predictions")

    scores = [0.9, 0.2]
    path = save_predictions("logreg", "val", scores)
    saved = load_predictions("logreg", "val")

    assert path.name == "logreg_val.csv"
    assert list(saved.columns) == PREDICTION_COLUMNS

    # pair columns are copied from the pair file, in the same order
    assert saved[["idx_a", "idx_b", "same"]].equals(PAIRS)
    assert np.allclose(saved["score"], scores)


# skips, instead of fails, for any model and split without a saved file yet
@pytest.mark.parametrize("split", PREDICTION_SPLITS)
@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_saved_prediction_files(model_name, split):
    """Each real saved file lines up with its pair file and has no missing scores."""
    if not predictions_path(model_name, split).exists():
        pytest.skip(f"{model_name} scores for {split} not saved yet")
    if not PAIRS_FILES[split].exists():
        pytest.skip(f"pairs_{split}.csv not found")

    saved = load_predictions(model_name, split)
    pairs = pd.read_csv(PAIRS_FILES[split])

    assert saved[["idx_a", "idx_b", "same"]].equals(pairs)
    assert saved["score"].notna().all()
