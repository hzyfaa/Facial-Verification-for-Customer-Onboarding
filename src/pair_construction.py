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

from src.config import FACES_CSV, ROOT_DIR, N_PAIRS, PAIRS_FILES, RANDOM_SEED, SPLITS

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


def different_person_pairs(
    split_faces: pd.DataFrame, n_pairs: int, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Sample different-person pairs from one split.

    Two images are drawn at random. We keep the draw only if they show two
    different people and the pair hasn't been drawn before.
    This repeats until n_pairs pairs are collected.
    Every image in the split is equally likely to be drawn.

    Input:
        - split_faces: rows of faces_clean.csv for one split, keeping the CSV's
            row numbers as the index
        - n_pairs: number of pairs to draw
        - rng: seeded random number generator

    Returns:
        DataFrame with columns idx_a, idx_b, same (always 0), where idx_a < idx_b
    """
    rows = split_faces.index.to_numpy()
    labels = split_faces["label"].to_numpy()

    # all pairs in the split minus same-person ones
    n_images = len(rows)
    n_same = sum(k * (k - 1) // 2 for k in split_faces["label"].value_counts())
    n_possible = n_images * (n_images - 1) // 2 - n_same
    if n_pairs > n_possible:
        raise ValueError(
            f"Asked for {n_pairs} different-person pairs, only {n_possible} exist"
        )
    # kept in the order drawn, so results are reproducible
    pairs = []
    # fast check for pairs already drawn
    seen = set()
    while len(pairs) < n_pairs:
        a, b = rng.integers(n_images, size=2)
        # same person or the same image, so skip
        if labels[a] == labels[b]:
            continue
        pair = (min(rows[a], rows[b]), max(rows[a], rows[b]))
        # already drawn, so skip
        if pair in seen:
            continue
        seen.add(pair)
        pairs.append(pair)

    pairs = np.array(pairs)
    return pd.DataFrame({"idx_a": pairs[:, 0], "idx_b": pairs[:, 1], "same": 0})


def build_split_pairs(
    split_faces: pd.DataFrame, n_pairs: int, rng: np.random.Generator
) -> pd.DataFrame:
    """
    Build one split's pairs: half same-person, half different-person

    The rows are shuffled so same-person and different-person pairs are mixed.
    Otherwise all 1s would come before all 0s, and any tool that splits rows in
    order (mainly, scikit-learn's KFold, which doesn't shuffle by default) would
    get folds containing only one kind of pair.

    Input:
        - split_faces: rows of faces_clean.csv for one split, keeping the CSV's
            row numbers as the index
        - n_pairs: total number of pairs (must be even)
        - rng: seeded random number generator

    Returns:
        DataFrame with columns idx_a, idx_b, same
    """
    if n_pairs % 2:
        raise ValueError(f"n_pairs must be even for a 50/50 split. Got {n_pairs} instead.")

    half = n_pairs // 2
    pairs = pd.concat(
        [
            same_person_pairs(split_faces, half, rng),
            different_person_pairs(split_faces, half, rng),
        ],
        ignore_index=True,
    )
    # 'frac=1' takes 100% of the rows in random order
    # we use random_state=rng to shuffle using our seeded generator
    # reset_index(drop=True) renumbers them after the shuffle
    return pairs.sample(frac=1, random_state=rng).reset_index(drop=True)


def main():
    """Build pairs for every split and save them to PAIRS_FILES."""

    faces = load_faces()
    # one independent random generator per split, all derived from RANDOM_SEED,
    # so changing one split's pair count doesn't change the other splits' pairs
    rngs = np.random.default_rng(RANDOM_SEED).spawn(len(SPLITS))

    for split, rng in zip(SPLITS, rngs):
        split_faces = faces[faces["split"] == split]
        pairs = build_split_pairs(split_faces, N_PAIRS[split], rng)

        path = PAIRS_FILES[split]
        path.parent.mkdir(parents=True, exist_ok=True)
        pairs.to_csv(path, index=False)

        n_same = int(pairs["same"].sum())
        print(
            f"{split}: {len(pairs)} pairs ({n_same} same-person) "
            f"saved to {path.relative_to(ROOT_DIR)}"
        )


if __name__ == "__main__":
    main()