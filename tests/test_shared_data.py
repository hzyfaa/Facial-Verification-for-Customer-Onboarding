"""
Automated checks for src/shared_data.py.

run (from the repository root, in the .venv environment):
    python -m pytest tests/test_shared_data.py -v

Every test builds a tiny mock copy of the data files in a temporary folder,
so the real data/ folder is never read or changed.
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import (
    EMBEDDING_DIM,
    EMBEDDINGS_FILE,
    FACES_CSV,
    PAIRS_FILES,
    ROOT_DIR,
)
from src.shared_data import DATA_FILES, check_data, pack, unpack

# size of the made-up dataset
N_IMAGES = 6


def inside(root: Path, path: Path) -> Path:
    """The same file as path, but inside the folder root instead of this repo."""
    return root / path.relative_to(ROOT_DIR)


# Test data
# tmp_path is a built-in pytest fixture: an empty temporary folder that is
# created fresh for each test and deleted afterwards

@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A made-up repository folder holding small, consistent data files."""
    root = tmp_path / "source"

    faces = pd.DataFrame(
        {"label": ["id_00", "id_00", "id_01", "id_01", "id_02", "id_02"]}
    )
    inside(root, FACES_CSV).parent.mkdir(parents=True)
    faces.to_csv(inside(root, FACES_CSV), index=False)

    inside(root, EMBEDDINGS_FILE).parent.mkdir(parents=True)
    rng = np.random.default_rng(0)
    np.save(inside(root, EMBEDDINGS_FILE), rng.random((N_IMAGES, EMBEDDING_DIM)))

    # one same-person and one different-person pair per split
    pairs = pd.DataFrame({"idx_a": [0, 0], "idx_b": [1, 2], "same": [1, 0]})
    for path in PAIRS_FILES.values():
        pairs.to_csv(inside(root, path), index=False)

    return root


def make_zip(source: Path, tmp_path: Path) -> Path:
    """Pack the made-up data files into a zip and return its path."""
    zip_path = tmp_path / "shared.zip"
    files = [inside(source, path) for path in DATA_FILES]
    pack(files, zip_path, root=source)
    return zip_path


# Tests
def test_pack_then_unpack_gives_identical_files(source, tmp_path):
    """Files unpacked into an empty folder are byte-for-byte the originals."""
    zip_path = make_zip(source, tmp_path)

    # an empty folder, like a fresh clone
    teammate = tmp_path / "teammate"

    unpack(zip_path, root=teammate)

    for path in DATA_FILES:
        original = inside(source, path).read_bytes()
        assert inside(teammate, path).read_bytes() == original
    # no problems found
    assert check_data(root=teammate) == []


def test_check_data_reports_missing_file(source):
    """A missing data file is reported by name."""
    # delete one file
    inside(source, PAIRS_FILES["val"]).unlink()

    problems = check_data(root=source)

    assert problems == ["missing data/embeddings/pairs_val.csv"]


def test_check_data_reports_mismatched_embeddings(source):
    """Embeddings with the wrong number of rows (e.g. from another run) are caught."""
    np.save(inside(source, EMBEDDINGS_FILE), np.zeros((N_IMAGES - 1, EMBEDDING_DIM)))

    problems = check_data(root=source)

    assert len(problems) == 1
    assert "embeddings.npy has shape" in problems[0]


def test_check_data_reports_pair_pointing_past_the_images(source):
    """A pair that refers to an image row that doesn't exist is caught."""
    bad_pairs = pd.DataFrame({"idx_a": [0], "idx_b": [N_IMAGES], "same": [0]})
    bad_pairs.to_csv(inside(source, PAIRS_FILES["test"]), index=False)

    problems = check_data(root=source)

    assert problems == ["pairs_test.csv refers to images not in faces_clean.csv"]


def test_unpack_refuses_files_outside_data(tmp_path):
    """A zip containing anything outside data/ is rejected and nothing is extracted."""
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("src/config.py", "overwritten!")

    target = tmp_path / "target"
    with pytest.raises(ValueError):
        unpack(zip_path, root=target)

    assert not (target / "src" / "config.py").exists()