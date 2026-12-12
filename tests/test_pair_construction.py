"""
Automated checks for src/pair_construction.py

run (from the repository root, in .venv environment):
    python -m pytest tests/test_pair_construction.py -v

The first tests use a small made up dataset, so they run in under a second and
need no downloaded data.

The last test checks the real saved pair files and is
skipped if they haven't been created yet.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import FACES_CSV, PAIRS_FILES, RANDOM_SEED, SPLITS
from src.pair_construction import (
    build_split_pairs,
    different_person_pairs,
    same_person_pairs,
)

# Test data
@pytest.fixture
def faces() -> pd.DataFrame:
    """
    Made up table: 10 people x 5 images, people 0-5 in train, 6-7 in val,
    8-9 in test. Row numbers play the role of the CSV row numbers.
    """
    # person number for each image: 0,0,0,0,0, 1,1,1,1,1, ..., 9,9,9,9,9
    people = np.repeat(np.arange(10), 5)
    # split for each person (6 train, 2 val, 2 test, like 70/15/15 but mini)
    split_of_person = ["train"] * 6 + ["val"] * 2 + ["test"] * 2
    return pd.DataFrame(
        {
            # e.g. "id_03"
            "label": [f"id_{p:02d}" for p in people],
            "split": [split_of_person[p] for p in people],
        }
    )


@pytest.fixture
def train(faces: pd.DataFrame) -> pd.DataFrame:
    """Only the training rows of the made up table"""
    return faces[faces["split"] == "train"]

# Shared rules
def check_pairs(pairs: pd.DataFrame, faces: pd.DataFrame, split: str) -> None:
    """Rules every pair file must follow"""
    labels = faces["label"].to_numpy()
    splits = faces["split"].to_numpy()
    idx_a, idx_b = pairs["idx_a"].to_numpy(), pairs["idx_b"].to_numpy()
    # exactly the agreed columns, in agreed order
    assert list(pairs.columns) == ["idx_a", "idx_b", "same"]
    # both images come from the requested split (no identity leakage)
    assert (splits[idx_a] == split).all() and (splits[idx_b] == split).all()
    # same is 1 exactly when both images show the same person
    assert ((labels[idx_a] == labels[idx_b]) == (pairs["same"] == 1)).all()
    # each pair is written one way only, which also rules out self-pairs
    assert (idx_a < idx_b).all()
    # no pair appears twice
    assert not pairs.duplicated(["idx_a", "idx_b"]).any()

# Tests on the made-up data
def test_same_person_pairs(faces, train):
    """same_person_pairs() returns the requested number of valid same-person pairs"""
    pairs = same_person_pairs(train, 20, np.random.default_rng(RANDOM_SEED))

    assert len(pairs) == 20
    assert (pairs["same"] == 1).all()

    check_pairs(pairs, faces, "train")


def test_different_person_pairs(faces, train):
    """different_person_pairs() returns the requested number of valid pairs"""
    pairs = different_person_pairs(train, 20, np.random.default_rng(RANDOM_SEED))

    assert len(pairs) == 20
    assert (pairs["same"] == 0).all()

    check_pairs(pairs, faces, "train")

# run this test once per split: train, val and test
@pytest.mark.parametrize("split", SPLITS)
def test_build_split_pairs(faces, split):
    """build_split_pairs() returns the requested number of valid pairs for each split, half of them same-person"""
    split_faces = faces[faces["split"] == split]
    pairs = build_split_pairs(split_faces, 10, np.random.default_rng(RANDOM_SEED))

    assert len(pairs) == 10
    # exactly half same-person
    assert pairs["same"].sum() == 5

    check_pairs(pairs, faces, split)


def test_same_seed_gives_same_pairs(train):
    """Two runs with the same seed produce identical pairs"""
    first = build_split_pairs(train, 20, np.random.default_rng(RANDOM_SEED))
    second = build_split_pairs(train, 20, np.random.default_rng(RANDOM_SEED))
    # fails with a description of the first difference if the tables differ
    pd.testing.assert_frame_equal(first, second)


def test_too_many_pairs_raises(train):
    """Asking for more pairs than possible raises an error"""
    # pytest.raises passes only if the code inside raises a ValueError
    # 6 people x 10 possible same-person pairs each (5 images: 5 x 4 / 2) = 60
    with pytest.raises(ValueError):
        same_person_pairs(train, 61, np.random.default_rng(RANDOM_SEED))
    # 30 images give 30 x 29 / 2 = 435 pairs in total
    # 435 - 60 same-person = 375
    with pytest.raises(ValueError):
        different_person_pairs(train, 376, np.random.default_rng(RANDOM_SEED))


def test_odd_pair_count_raises(train):
    """An odd pair count can't be split 50/50, so it raises an error"""
    with pytest.raises(ValueError):
        build_split_pairs(train, 11, np.random.default_rng(RANDOM_SEED))

# Test on the real saved files
# skipif skips (rather than fails) this test when the pair files don't exist
# yet (for anyone who hasn't run pair construction)
@pytest.mark.skipif(
    not all(path.exists() for path in PAIRS_FILES.values()),
    reason="pair files not created yet (run python -m src.pair_construction)",
)
def test_saved_pair_files():
    """The saved pair files follow every rule, and no pair appears in two splits"""
    faces = pd.read_csv(FACES_CSV)
    pair_sets = []
    for split in SPLITS:
        pairs = pd.read_csv(PAIRS_FILES[split])
        # ensure 50/50 balance
        assert pairs["same"].mean() == 0.5
        check_pairs(pairs, faces, split)
        pair_sets.append(set(zip(pairs["idx_a"], pairs["idx_b"])))

    # no pair should appear in two splits
    train_pairs, val_pairs, test_pairs = pair_sets
    assert not (train_pairs & val_pairs or train_pairs & test_pairs)
    assert not val_pairs & test_pairs
