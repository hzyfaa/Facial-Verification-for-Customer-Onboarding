"""Central configuration: paths and constants shared by every notebook.

everyone uses the same splits, random seed, and folder locations, which keeps results reproducible.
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

# One seed for everything (splits, pair sampling, models)
RANDOM_SEED = 42

# Fractions of IDENTITIES (not images) assigned to each split
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# CASIA-WebFace subset (chosen with RANDOM_SEED)
N_IDENTITIES = 1000
IMAGES_PER_IDENTITY = 20

IMAGE_SIZE = 160  # InceptionResNetV1 expects 160x160 face crops
EMBEDDING_DIM = 512
