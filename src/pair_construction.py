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

def main():
    """Build pairs for every split and save them to PAIRS_FILES."""
    raise NotImplementedError("Pair construction not implemented yet.")

if __name__ == "__main__":
    main()