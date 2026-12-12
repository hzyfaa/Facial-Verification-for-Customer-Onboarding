"""
Data preparation for the facial verification project.

How to run (from the repository root, with the virtual environment active):

    python -m src.data_preparation

Downloads CASIA-WebFace into data/raw/ (first run only), extracts a subset chosen with
RANDOM_SEED (N_IDENTITIES people x IMAGES_PER_IDENTITY images) to data/processed/casia_subset/,
removes duplicates and reviewed files (DROP), checks crop size and mode, and saves
data/processed/faces_clean.csv. Requires a Kaggle API token at ~/.kaggle/access_token.

Other modules can reuse the functions: from src.data_preparation import load_faces_df
"""

import struct
import sys
from src.config import IMAGE_SIZE, INTERIM_DIR, PROCESSED_DIR, RAW_DIR, FACES_CSV
from src.config import IMAGES_PER_IDENTITY, N_IDENTITIES, RANDOM_SEED
from src.config import TRAIN_FRAC, VAL_FRAC
from src.config import ROOT_DIR as PROJECT_ROOT

import imagehash
import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

DATASET = "debarghamitraroy/casia-webface"

DATASET_DIR = RAW_DIR / "casia-webface"
INDEX_FILE = INTERIM_DIR / "casia_index.csv"
CONFLICTS_FILE = INTERIM_DIR / "cross_person_duplicates.csv"
SUBSET_DIR = PROCESSED_DIR / "casia_subset"

# Extra people/images extracted so duplicates and dropped files can be replaced
SPARE_IDENTITIES = 20
SPARE_IMAGES = 5

# Set to True to flip through a sample of people's crops for the manual review
REVIEW = False
REVIEW_SAMPLE = 25

# File names to remove after the review (cross-person conflicts, bad crops, wrong person)
DROP = [
    # "id_00042_123456.jpg",
]

# train.rec is MXNet RecordIO; read it directly so MXNet isn't needed
RECORD_MAGIC = 0xCED7230A
HEADER_FORMAT = "IfQQ"  # flag, label, id, id2
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)


def download_dataset():
    """Download the dataset into data/raw/ the first time; return the folder holding train.rec."""
    found = list(DATASET_DIR.rglob("train.rec")) if DATASET_DIR.exists() else []
    if not found:
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        kagglehub.dataset_download(DATASET, output_dir=str(DATASET_DIR))
        found = list(DATASET_DIR.rglob("train.rec"))
    if not found:
        sys.exit(f"train.rec not found under {DATASET_DIR.relative_to(PROJECT_ROOT)}")
    return found[0].parent


def read_property(rec_dir):
    """property file: 'num_classes,height,width'."""
    num_classes, height, width = (
        int(x) for x in (rec_dir / "property").read_text().split(",")
    )
    return num_classes, height, width


def read_offsets(rec_dir):
    """train.idx: one 'record_index<TAB>byte_offset' line per record."""
    offsets = {}
    with open(rec_dir / "train.idx") as f:
        for line in f:
            key, offset = line.split()
            offsets[int(key)] = int(offset)
    return offsets


def read_record(f, offset):
    """Read one RecordIO record (re-joins records that were split into parts)."""
    f.seek(offset)
    parts = []
    while True:
        magic, lrecord = struct.unpack("II", f.read(8))
        if magic != RECORD_MAGIC:
            raise ValueError(f"Corrupt record at byte {offset}")
        cflag, length = lrecord >> 29, lrecord & ((1 << 29) - 1)
        parts.append(f.read(length))
        f.read((4 - length % 4) % 4)  # records are padded to 4 bytes
        if cflag in (0, 3):  # 0 = whole record, 3 = last part
            break
    return struct.pack("I", RECORD_MAGIC).join(parts)


def unpack_record(record):
    """Split a record into (label, image bytes). The label may be a single float or an array."""
    flag, label, _, _ = struct.unpack(HEADER_FORMAT, record[:HEADER_SIZE])
    payload = record[HEADER_SIZE:]
    if flag > 0:
        label = struct.unpack(f"{flag}f", payload[: 4 * flag])
        payload = payload[4 * flag :]
    return label, payload


def build_index(rec_dir) -> pd.DataFrame:
    """One row per image record: record index and CASIA class id. Cached after the first run."""
    if INDEX_FILE.exists():
        return pd.read_csv(INDEX_FILE)

    offsets = read_offsets(rec_dir)
    with open(rec_dir / "train.rec", "rb") as f:
        # In InsightFace packs, record 0 is a header: images are records 1 .. label[0] - 1
        label0, _ = unpack_record(read_record(f, offsets[0]))
        if isinstance(label0, tuple):
            image_keys = range(1, int(label0[0]))
        else:
            image_keys = sorted(offsets)

        rows = []
        for key in image_keys:
            f.seek(offsets[key] + 8)
            flag, label, _, _ = struct.unpack(HEADER_FORMAT, f.read(HEADER_SIZE))
            if flag > 0:
                label = struct.unpack("f", f.read(4))[0]
            rows.append((key, int(label)))

    index = pd.DataFrame(rows, columns=["record_idx", "casia_class"])
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    index.to_csv(INDEX_FILE, index=False)
    return index


def load_faces_df() -> pd.DataFrame:
    """Extract a RANDOM_SEED subset (with spares) and return one row per image: path, label, image number."""
    rec_dir = download_dataset()
    index = build_index(rec_dir)
    offsets = read_offsets(rec_dir)

    # People with enough images, in a seeded order
    counts = index.groupby("casia_class").size()
    eligible = counts[counts >= IMAGES_PER_IDENTITY].index.to_numpy()
    rng = np.random.default_rng(RANDOM_SEED)
    people = rng.permutation(eligible)[: N_IDENTITIES + SPARE_IDENTITIES]
    records = index.groupby("casia_class")["record_idx"].apply(np.array)

    rows = []
    with open(rec_dir / "train.rec", "rb") as f:
        for casia_class in people:
            label = f"id_{casia_class:05d}"
            picks = rng.permutation(records[casia_class])[
                : IMAGES_PER_IDENTITY + SPARE_IMAGES
            ]
            for img_num, record_idx in enumerate(picks, start=1):
                fname = f"{label}_{record_idx}.jpg"
                out = SUBSET_DIR / label / fname
                if not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(
                        unpack_record(read_record(f, offsets[record_idx]))[1]
                    )
                rows.append(
                    {
                        "filename": fname,
                        # Paths relative to the project root, so the CSV works on any teammate's computer
                        "image_path": str(out.relative_to(PROJECT_ROOT)),
                        "label": label,
                        "img_num": img_num,
                        "record_idx": int(record_idx),
                    }
                )

    # Rows stay in seeded order so take_subset keeps the first people/images
    return pd.DataFrame(rows)


def add_image_info(df: pd.DataFrame) -> pd.DataFrame:
    """Record size and mode so you can confirm the dataset's native crop size (112x112) and are RGB."""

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


def take_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Keep IMAGES_PER_IDENTITY images per person, then the first N_IDENTITIES people that still have enough."""
    df = df.groupby("label").head(IMAGES_PER_IDENTITY)
    df = df[df.groupby("label")["filename"].transform("size") == IMAGES_PER_IDENTITY]
    people = df["label"].drop_duplicates().head(N_IDENTITIES)
    if len(people) < N_IDENTITIES:
        print(
            f"Warning: only {len(people)} people have {IMAGES_PER_IDENTITY} usable images"
        )
    df = df[df["label"].isin(people)]
    return df.sort_values(["label", "img_num"]).reset_index(drop=True)


def split_identities(df: pd.DataFrame) -> pd.DataFrame:
    """Assign each person (not image) to train/val/test with RANDOM_SEED, so no person is in two splits."""
    people = np.random.default_rng(RANDOM_SEED).permutation(sorted(df["label"].unique()))
    n_train = round(len(people) * TRAIN_FRAC)
    n_val = round(len(people) * VAL_FRAC)
    split = {p: "train" for p in people[:n_train]}
    split.update({p: "val" for p in people[n_train : n_train + n_val]})
    split.update({p: "test" for p in people[n_train + n_val :]})  # remaining ~TEST_FRAC
    df["split"] = df["label"].map(split)
    return df


def check_crops(df: pd.DataFrame, native_size) -> pd.DataFrame:
    """Flag crops that don't match the dataset's native size or aren't RGB (uses the columns from add_image_info)."""
    height, width = native_size
    bad = df[(df["width"] != width) | (df["height"] != height) | (df["mode"] != "RGB")]
    print(f"Crops that aren't {width}x{height} RGB:", len(bad))
    if len(bad):
        print(bad[["filename", "width", "height", "mode"]])
    if (width, height) != (IMAGE_SIZE, IMAGE_SIZE):
        print(
            f"Note: crops are {width}x{height}, the model expects {IMAGE_SIZE}x{IMAGE_SIZE}. Resize at the embedding step."
        )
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
    """
    Run data preparation.

    Downloads CASIA-WebFace (first run only), removes reviewed and duplicate images,
    stops if the same image is filed under two people, takes the seeded subset,
    checks the crops, splits people into train / val / test, and saves
    data/processed/faces_clean.csv.
    """
    num_classes, height, width = read_property(download_dataset())
    print(f"CASIA-WebFace: {num_classes} people, native crop size {width}x{height}")

    df = load_faces_df()
    print("Loaded:", len(df), "images of", df["label"].nunique(), "people")

    before = len(df)
    df = df[~df["filename"].isin(DROP)].reset_index(drop=True)
    print("Dropped after review:", before - len(df), "of", len(DROP), "listed")

    df = add_image_info(df)
    df = add_phash(df)

    # Stop if any image is filed under two different people: these need a manual decision
    conflicts = find_cross_person_duplicates(df)
    if len(conflicts):
        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        conflicts[["phash", "filename", "label", "image_path"]].to_csv(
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
    df = take_subset(df)
    df = check_crops(df, (height, width))

    if REVIEW:
        people = (
            df["label"]
            .drop_duplicates()
            .sample(REVIEW_SAMPLE, random_state=RANDOM_SEED)
        )
        for person in sorted(people):
            contact_sheet(df, person)

    df = df.drop(columns=["phash"])
    df["label_id"] = df["label"].astype("category").cat.codes  # after all removals
    df = split_identities(df)

    FACES_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(FACES_CSV, index=False)

    print("Clean:", len(df), "images of", df["label"].nunique(), "people")
    print("Images per person:", df.groupby("label").size().unique())
    print("People per split:\n", df.groupby("split")["label"].nunique())
    print("Sizes:\n", df[["width", "height"]].value_counts())
    print("Modes:\n", df["mode"].value_counts())
    print("Saved to", FACES_CSV.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
