"""
Data preparation for the facial verification project.

How to run (from the repository root, with the virtual environment active):

    python -m src.data_preparation

Downloads the Kaggle Face Recognition Dataset into data/raw/ (first run only), removes
duplicates and reviewed files (DROP), checks crop size and mode, and saves
data/processed/faces_clean.csv. Requires a Kaggle API token at ~/.kaggle/access_token.

Other modules can reuse the functions: from src.data_preparation import load_faces_df
"""

import os
import sys
from src.config import DATA_DIR, IMAGE_SIZE, PROCESSED_DIR, RAW_DIR
from src.config import ROOT_DIR as PROJECT_ROOT

import imagehash
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

DATASET = "vasukipatel/face-recognition-dataset"

DATASET_DIR = RAW_DIR / "face-recognition-dataset"
INTERIM_DIR = DATA_DIR / "interim"
CONFLICTS_FILE = INTERIM_DIR / "cross_person_duplicates.csv"
OUTPUT_FILE = PROCESSED_DIR / "faces_clean.csv"

# Set to True to flip through every person's crops for the manual review
REVIEW = False

# File names to remove after the review (cross-person conflicts, bad crops, wrong person)
DROP = [
    # "Brad Pitt_57.jpg",
]


def download_dataset():
    """Download the dataset into data/raw/ the first time; skip if it's already there."""
    if not (DATASET_DIR / "Faces" / "Faces").exists():
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        kagglehub.dataset_download(DATASET, output_dir=str(DATASET_DIR))
    return DATASET_DIR


def load_faces_df() -> pd.DataFrame:
    """One row per face crop: path, matching original photo, person label, image number."""
    root = download_dataset()
    faces_dir = root / "Faces" / "Faces"
    orig_dir = root / "Original Images" / "Original Images"

    rows = []
    for fname in os.listdir(faces_dir):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        stem, _ = os.path.splitext(fname)
        label, img_num = stem.rsplit("_", 1)
        orig_path = orig_dir / label / fname
        rows.append(
            {
                "filename": fname,
                # Paths relative to the project root, so the CSV works on any teammate's computer
                "image_path": str((faces_dir / fname).relative_to(PROJECT_ROOT)),
                "orig_path": (
                    str(orig_path.relative_to(PROJECT_ROOT))
                    if orig_path.exists()
                    else None
                ),
                "label": label,
                "img_num": int(img_num),
            }
        )

    return pd.DataFrame(rows).sort_values(["label", "img_num"]).reset_index(drop=True)


def add_image_info(df: pd.DataFrame) -> pd.DataFrame:
    """Record size and mode so you can confirm the crops are 160x160 RGB."""

    def info(path):
        with Image.open(PROJECT_ROOT / path) as img:
            return pd.Series(
                {"width": img.width, "height": img.height, "mode": img.mode}
            )

    return df.join(df["image_path"].apply(info))


def add_phash(df: pd.DataFrame) -> pd.DataFrame:
    """Perceptual hash per image: identical or re-saved copies get the same hash."""

    def phash(path):
        with Image.open(PROJECT_ROOT / path) as img:
            return str(imagehash.phash(img))

    df["phash"] = df["image_path"].apply(phash)
    return df


def find_cross_person_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Images whose hash appears under more than one person (likely labelling errors)."""
    return (
        df.groupby("phash")
        .filter(lambda g: g["label"].nunique() > 1)
        .sort_values(["phash", "label"])
    )


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Same image twice for the same person: keep the first (lowest img_num)."""
    before = len(df)
    df = df.drop_duplicates(subset=["label", "phash"], keep="first").reset_index(
        drop=True
    )
    print("Duplicates removed:", before - len(df))
    return df


def check_crops(df: pd.DataFrame) -> pd.DataFrame:
    """Flag crops that aren't 160x160 RGB (uses the columns from add_image_info)."""
    width = height = IMAGE_SIZE
    bad = df[(df["width"] != width) | (df["height"] != height) | (df["mode"] != "RGB")]
    print("Crops that aren't {width}x{height} RGB:", len(bad))
    if len(bad):
        print(bad[["filename", "width", "height", "mode"]])
    return df


def contact_sheet(df: pd.DataFrame, label: str, n: int = 120, cols: int = 12) -> None:
    """Show a person's crops in a grid to quickly spot wrong people or bad crops."""
    sub = df[df["label"] == label].head(n)
    rows = int(np.ceil(len(sub) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.2, rows * 1.4))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (_, r) in zip(np.ravel(axes), sub.iterrows()):
        with Image.open(PROJECT_ROOT / r["image_path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(r["img_num"], fontsize=7)
    fig.suptitle(label)
    plt.tight_layout()
    plt.show()


def main():
    df = load_faces_df()
    print("Loaded:", len(df), "images of", df["label"].nunique(), "people")

    df = df[~df["filename"].isin(DROP)].reset_index(drop=True)
    print("Dropped after review:", len(DROP))

    df = add_image_info(df)
    df = add_phash(df)

    # Stop if any image is filed under two different people: these need a manual decision
    conflicts = find_cross_person_duplicates(df)
    if len(conflicts):
        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        conflicts[["phash", "filename", "label", "image_path", "orig_path"]].to_csv(
            CONFLICTS_FILE, index=False
        )
        print(conflicts[["filename", "label"]])
        sys.exit(
            f"\n{len(conflicts)} images appear under more than one person. "
            f"Details saved to {CONFLICTS_FILE.relative_to(PROJECT_ROOT)}.\n"
            "Add the mislabelled file(s) to DROP and run again."
        )
    print("Same image under different people: 0")

    df = remove_duplicates(df)
    df = check_crops(df)

    if REVIEW:
        for person in sorted(df["label"].unique()):
            contact_sheet(df, person)

    df = df.drop(columns=["phash"])
    df["label_id"] = df["label"].astype("category").cat.codes  # after all removals

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print("Clean:", len(df), "images of", df["label"].nunique(), "people")
    print("Sizes:\n", df[["width", "height"]].value_counts())
    print("Modes:\n", df["mode"].value_counts())
    print("Crops with a matching original:", df["orig_path"].notna().sum())
    print("Saved to", OUTPUT_FILE.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
