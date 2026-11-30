"""
Central configuration: paths and constants shared by every notebook.

Everyone uses the same splits, random seed, and folder locations,
which keeps results reproducible.
"""

from pathlib import Path

# root
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"

RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
METRICS_DIR = RESULTS_DIR / "metrics"
# split names, as used in the "split" column of faces_clean.csv
SPLITS = ("train", "val", "test")

# --- files passed between pipeline steps ---
# written by data preparation
FACES_CSV = PROCESSED_DIR / "faces_clean.csv"
# written by feature extraction
EMBEDDINGS_FILE = EMBEDDINGS_DIR / "embeddings.npy"
# written by pair construction (one file per split)
PAIRS_FILES = {split: EMBEDDINGS_DIR / f"pairs_{split}.csv" for split in SPLITS}
# zips written by shared data packaging
SHARED_DIR = DATA_DIR / "shared"
# written by each model notebook, read by the comparison and threshold notebooks
# one file per model per split: <model>_<split>.csv
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

# model names used in prediction file names
MODEL_NAMES = ("cosine", "logreg", "svm", "rf")

# splits that model scores are saved for
# val: tuning thresholds, test: final results
PREDICTION_SPLITS = ("val", "test")

# One seed for everything (splits, pair sampling, models)
RANDOM_SEED = 42

# Fractions of IDENTITIES (not images) assigned to each split
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# CASIA-WebFace subset (chosen with RANDOM_SEED)
N_IDENTITIES = 1000
IMAGES_PER_IDENTITY = 20

# face images and embeddings
# InceptionResNetV1 expects 160x160
# CASIA crops are 112x112 and are resized when embedding
IMAGE_SIZE = 160
EMBEDDING_DIM = 512

# pretrained weights for the frozen feature extractor.
# * Must stay "vggface2"
PRETRAINED_WEIGHTS = "vggface2"

# images embedded at a time (lower it if you run out of memory).
EMBEDDING_BATCH_SIZE = 64

# pairs per split: half same-person, half different-person
N_PAIRS = {"train": 20000, "val": 5000, "test": 5000}