import os
from pathlib import Path

import imagehash
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

DATASET = "vasukipatel/face-recognition-dataset"

# Paths relative to this script, so it works no matter where you run it from.
# If this script lives in a subfolder (e.g. src/), change to .parent.parent
PROJECT_ROOT = PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "face-recognition-dataset"
OUTPUT_FILE = PROJECT_ROOT / "data" / "processed" / "faces_clean.csv"

# Set to True to flip through every person's crops for the manual review
REVIEW = False

# File names to remove after the review (cross-person conflicts, bad crops, wrong person)
DROP = [
    # "Brad Pitt_57.jpg",
]


def download_dataset() -> Path:
    """Download the dataset into data/raw/ the first time; skip if it's already there."""
    if not (RAW_DIR / "Faces" / "Faces").exists():
        RAW_DIR.mkdir(parents=True, exist_ok=True)
        kagglehub.dataset_download(DATASET, output_dir=str(RAW_DIR))
    return RAW_DIR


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
        with Image.open(path) as img:
            return pd.Series(
                {"width": img.width, "height": img.height, "mode": img.mode}
            )

    return df.join(df["image_path"].apply(info))


def add_phash(df: pd.DataFrame) -> pd.DataFrame:
    """Perceptual hash per image: identical or re-saved copies get the same hash."""

    def phash(path):
        with Image.open(path) as img:
            return str(imagehash.phash(img))

    df["phash"] = df["image_path"].apply(phash)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    # Same image filed under two different people = labelling problem -> check by hand
    conflicts = df.groupby("phash").filter(lambda g: g["label"].nunique() > 1)
    print("Same image under different people:", len(conflicts))
    if len(conflicts):
        print(conflicts[["filename", "label"]])

    # Same image twice for the same person -> keep the first (lowest img_num)
    before = len(df)
    df = df.drop_duplicates(subset=["label", "phash"], keep="first").reset_index(
        drop=True
    )
    print("Duplicates removed:", before - len(df))
    return df


def check_crops(df: pd.DataFrame) -> pd.DataFrame:
    """Flag crops that aren't 160x160 RGB (uses the columns from add_image_info)."""
    bad = df[(df["width"] != 160) | (df["height"] != 160) | (df["mode"] != "RGB")]
    print("Crops that aren't 160x160 RGB:", len(bad))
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
        with Image.open(r["image_path"]) as img:
            ax.imshow(img.convert("RGB"))
        ax.set_title(r["img_num"], fontsize=7)
    fig.suptitle(label)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Run from the project root so the relative image paths resolve
    os.chdir(PROJECT_ROOT)

    df = load_faces_df()
    print("Loaded:", len(df), "images of", df["label"].nunique(), "people")

    df = add_image_info(df)
    df = add_phash(df)
    df = remove_duplicates(df)
    df = check_crops(df)

    if REVIEW:
        for person in sorted(df["label"].unique()):
            contact_sheet(df, person)

    df = df[~df["filename"].isin(DROP)].reset_index(drop=True)
    print("Dropped after review:", len(DROP))

    df = df.drop(columns=["phash"])
    df["label_id"] = df["label"].astype("category").cat.codes  # after all removals

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_FILE, index=False)

    print(df.head())
    print("Clean:", len(df), "images of", df["label"].nunique(), "people")
    print("Sizes:\n", df[["width", "height"]].value_counts())
    print("Modes:\n", df["mode"].value_counts())
    print("Crops with a matching original:", df["orig_path"].notna().sum())
    print("Saved to", OUTPUT_FILE.relative_to(PROJECT_ROOT))
