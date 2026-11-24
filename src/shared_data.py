"""
package the pipeline's output files into a zip, and unpack them

Mainly produces the dataset copy included in the final deliverable.
We can also use the same data files without having to rerun the pipeline

How to run (from the repository root, in the .venv environment):

    python -m src.shared_data pack                # zip for teammates (data only)
    python -m src.shared_data pack --with-images  # zip for the submission
    python -m src.shared_data unpack <zip file>   # extract into the repo and check

Zips are written to data/shared/. Paths inside the zip match the repository,
so unpacking puts every file where the pipeline expects it.
"""

import sys
import argparse
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import numpy as np

from src.config import EMBEDDINGS_FILE, FACES_CSV, PAIRS_FILES, ROOT_DIR, SHARED_DIR, EMBEDDING_DIM

# everything the models need: the image list, the embeddings and the pairs
DATA_FILES = [FACES_CSV, EMBEDDINGS_FILE, *PAIRS_FILES.values()]


def files_to_pack(with_images: bool) -> list[Path]:
    """
    List the files to put in the zip.

    Input:
        with_images: also include the face images listed in faces_clean.csv
            (only the 20,000 images in use)

    Returns:
        absolute paths of the files to pack
    """
    missing = [path for path in DATA_FILES if not path.exists()]

    if missing:
        names = ", ".join(str(path.relative_to(ROOT_DIR)) for path in missing)
        raise FileNotFoundError(f"Missing {names}. Run the pipeline steps first.")

    files = list(DATA_FILES)

    if with_images:
        image_paths = pd.read_csv(FACES_CSV)["image_path"]
        files += [ROOT_DIR / path for path in image_paths]

    return files


def pack(files: list[Path], zip_path: Path, root: Path = ROOT_DIR) -> None:
    """
    Write files into a zip, storing each one by its path relative to root.

    Input:
        files: absolute paths of the files to pack
        zip_path: where to write the zip
        root: folder the stored paths are relative to
    """
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            # as_posix() writes "/" separators, so the zip works on every OS
            zf.write(path, arcname=path.relative_to(root).as_posix())


def unpack(zip_path: Path, root: Path = ROOT_DIR) -> list[str]:
    """
    Extract a zip made by pack() into root, replacing any existing copies.

    Only paths inside data/ are accepted, so a wrong or damaged zip can't write
    files anywhere else in the repository.

    Input:
        zip_path: the zip to extract
        root: folder to extract into

    Returns:
        the paths extracted, relative to root
    """
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        outside = [n for n in names if not n.startswith("data/") or ".." in n]

        if outside:
            raise ValueError(f"{zip_path.name} has files outside data/: {outside[:3]}")
        zf.extractall(root)

    return names


def check_data(root: Path = ROOT_DIR) -> list[str]:
    """
    Check the data files are present and consistent with each other.

    Catches the realistic mistakes: a missing file, or files from two different
    runs (e.g. embeddings that don't have one row per image in faces_clean.csv).

    Input:
        root: the repository root to check

    Returns:
        description of each problem found
    """

    def local(path: Path) -> Path:
        """Same file, but under root instead of this repository."""
        return root / path.relative_to(ROOT_DIR)

    missing = [p for p in DATA_FILES if not local(p).exists()]
    if missing:
        return [f"missing {p.relative_to(ROOT_DIR)}" for p in missing]

    problems = []
    n_images = len(pd.read_csv(local(FACES_CSV)))

    # mmap_mode="r" reads only the array's shape
    shape = np.load(local(EMBEDDINGS_FILE), mmap_mode="r").shape
    if shape != (n_images, EMBEDDING_DIM):
        problems.append(
            f"embeddings.npy has shape {shape}, expected ({n_images}, {EMBEDDING_DIM})"
        )

    for split, path in PAIRS_FILES.items():
        pairs = pd.read_csv(local(path))
        if pairs[["idx_a", "idx_b"]].to_numpy().max() >= n_images:
            problems.append(
                f"pairs_{split}.csv refers to images not in faces_clean.csv"
            )

    return problems


def main():
    """Run the pack or unpack command given on the command line."""

    parser = argparse.ArgumentParser(
        prog="python -m src.shared_data", description=__doc__.strip().splitlines()[0]
    )

    commands = parser.add_subparsers(dest="command", required=True)

    pack_cmd = commands.add_parser("pack", help="zip the data files into data/shared/")

    pack_cmd.add_argument(
        "--with-images",
        action="store_true",
        help="also include the face images",
    )

    unpack_cmd = commands.add_parser(
        "unpack", help="extract a shared zip into the repository and check it"
    )
    unpack_cmd.add_argument("zip_file", type=Path, help="path to the zip file")

    args = parser.parse_args()

    if args.command == "pack":
        files = files_to_pack(args.with_images)
        kind = "dropbox" if args.with_images else "data"
        zip_path = SHARED_DIR / f"faceverif-{kind}-{date.today():%Y-%m-%d}.zip"
        pack(files, zip_path)
        size_mb = zip_path.stat().st_size / 1e6

        print(
            f"Packed {len(files)} files into {zip_path.relative_to(ROOT_DIR)} "
            f"({size_mb:.1f} MB)"
        )

    if args.command == "unpack":
        names = unpack(args.zip_file)
        print(f"Extracted {len(names)} files from {args.zip_file.name}")

        problems = check_data()
        if problems:
            print("Problems found:")
            for problem in problems:
                print(f"  - {problem}")
            # non-zero exit code (failed)
            sys.exit(1)
        print("passed: all data files present and consistent")


if __name__ == "__main__":
    main()