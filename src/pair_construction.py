"""
builds same-person and different-person image pairs for each split.

run:
    python -m src.pair_construction

Input:  data/processed/faces_clean.csv
Output: data/embeddings/pairs_train.csv, pairs_val.csv, pairs_test.csv
        columns: idx_a, idx_b, same
        (
         idx = row number in faces_clean.csv,
         same = 1 for the same person,
         0 for different people.
         )

pairs never cross splits, and are half same-person and half different-person.
Also sampled with RANDOM_SEED so every run gives the same pairs.
"""

import itertools

import numpy as np
import pandas as pd

from src.config import FACES_CSV, ROOT_DIR

def load_faces() -> pd.DataFrame:
    """
    Read faces_clean.csv. Each image's row number corresponds to an idx in the pair files.

    Read here rather than imported from feature_extraction, because that module
    needs torch, which is only in the faceverif-emb environment.
    """
    if not FACES_CSV.exists():
        raise FileNotFoundError(
            f"{FACES_CSV.relative_to(ROOT_DIR)} not found. "
            "Run: python -m src.data_preparation."
        )
    return pd.read_csv(FACES_CSV)

def same_person_pairs(
    split_faces: pd.DataFrame, n_pairs: int, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Sample same-person pairs from one split.

    - Every possible pair of two different images of the same person is listed
        (20 images -> 190 pairs per person).
    - n_pairs are drawn at random without replacement.
    - No pair appears twice and every person is equally likely.

    Input:
        split_faces: rows of faces_clean.csv for one split, keeping the CSV's
            row numbers as the index
        n_pairs: number of pairs to draw
        rng: seeded random number generator

    Returns:
        DataFrame with columns idx_a, idx_b, same (always 1), where idx_a < idx_b
    """
    candidates = []

    # Use python’s built-in method to list every pair from a list,
    # each pair once, and in order
    for _, person in split_faces.groupby("label"):
        candidates.extend(itertools.combinations(person.index, 2))

    # The ValueError protects against someone later raising N_PAIRS beyond what’s possible.
    # Validation and test each have 28,500 possible same-person pairs,
    # so the current 2,500 is far below that.
    if n_pairs > len(candidates):
        raise ValueError(
            f"Asked for {n_pairs} same-person pairs, only {len(candidates)} exist"
        )

    # picks distinct positions at random from the candidate list
    picks = rng.choice(len(candidates), size=n_pairs, replace=False)

    pairs = np.array(candidates)[picks]
    return pd.DataFrame({"idx_a": pairs[:, 0], "idx_b": pairs[:, 1], "same": 1})

def main():
    """Build pairs for every split and save them to PAIRS_FILES."""
    raise NotImplementedError("Pair construction not implemented yet.")

if __name__ == "__main__":
    main()