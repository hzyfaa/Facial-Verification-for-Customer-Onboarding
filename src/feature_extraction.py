"""
Feature extraction: turn each face image into a 512-number embedding.

How to run (from the repository root, in the faceverif-emb conda environment):

    conda activate faceverif-emb
    python -m src.feature_extraction

Input:  data/processed/faces_clean.csv   (from python -m src.data_preparation)
Output: data/embeddings/embeddings.npy    (one row per CSV row, same order)

Uses a frozen InceptionResNetV1 pretrained on VGGFace2 (facenet-pytorch).
"""

import numpy as np
import pandas as pd
import torch
from facenet_pytorch import InceptionResnetV1, fixed_image_standardization
from PIL import Image
from torch.utils.data import Dataset
from src.config import FACES_CSV, IMAGE_SIZE, PRETRAINED_WEIGHTS, ROOT_DIR

def load_faces() -> pd.DataFrame:
    """Read faces_clean.csv: one row per image, in the order the embeddings will be saved."""
    if not FACES_CSV.exists():
        raise FileNotFoundError(
            f"{FACES_CSV.relative_to(ROOT_DIR)} not found. Run: python -m src.data_preparation."
        )
    return pd.read_csv(FACES_CSV)

def prepare_image(image_path: str) -> torch.Tensor:
    """
    Load one face crop and convert it to the network's input format.

    open as RGB ->
    resize it to [IMAGE_SIZE x IMAGE_SIZE] ->
    channels-first float tensor ->
    rescale pixels from [0, 255] to ~[-1, 1] (standardization that pretrained weights expect)

    Input:
        image_path: relative to the repository root

    Return:
        tensor shape: (3, IMAGE_SIZE, IMAGE_SIZE)
    """
    with Image.open(ROOT_DIR / image_path) as img:

        img = img.convert("RGB").resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.BILINEAR)

        pixels = np.asarray(img, dtype=np.float32)  # (height, width, 3)

    tensor = torch.from_numpy(pixels).permute(2, 0, 1)  # (3, height, width)

    return fixed_image_standardization(tensor)

class FaceImages(Dataset):
    """
    Images from faces_clean.csv, loaded in CSV order so batches line up with the CSV rows.

    Instead of loading every image up front, we use a pytorch dataset. Consider:
    - Memory: all 20,000 prepared images would take ~6 GB (3 x 160 x 160 float32 each).
      A Dataset loads each image only when requested, so DataLoader can process one
      batch (EMBEDDING_BATCH_SIZE images) at a time.
    - Batching: DataLoader needs an object with __len__ (how many items) and
      __getitem__ (load item i). Subclassing Dataset is PyTorch's standard way to provide them.
    - Order: with shuffle=False, items are requested as 0, 1, 2, ..., so row i of the
      embeddings matches row i of faces_clean.csv.

    Reference: PyTorch, "Datasets & DataLoaders",
    https://pytorch.org/tutorials/beginner/basics/data_tutorial.html
    """

    def __init__(self, faces: pd.DataFrame):
        self.paths = faces["image_path"].tolist()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        return prepare_image(self.paths[index])

def load_model(device: torch.device) -> InceptionResnetV1:
    """
    Load frozen pretrained face network, for constructing embeddings.

    - pretrained=PRETRAINED_WEIGHTS downloads the learned weights on first use (cached afterwards).
    - eval() switches off training-only behaviour, so the same image
      always gives the same embedding.
    - requires_grad_(False) freezes every weight: the network is a fixed feature extractor,
      and all learning happens later in the classifiers.

    Input:
        device: where to run the network (using src.device.get_device())

    Returns:
        the network, ready to embed batches of prepared images
    """

    model = InceptionResnetV1(pretrained=PRETRAINED_WEIGHTS).eval().to(device)
    model.requires_grad_(False)

    return model

def main():
    """Embed every image in faces_clean.csv and save the result."""
    raise NotImplementedError("Embedding extraction is not implemented yet.")

if __name__ == "__main__":
    main()