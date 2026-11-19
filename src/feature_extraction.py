"""
Feature extraction: turn each face image into a 512-number embedding.

How to run (from the repository root, in the faceverif-emb conda environment):

    conda activate faceverif-emb
    python -m src.feature_extraction

Input:  data/processed/faces_clean.csv   (from python -m src.data_preparation)
Output: data/embeddings/embeddings.npy    (one row per CSV row, same order)

Uses a frozen InceptionResNetV1 pretrained on VGGFace2 (facenet-pytorch).
"""

def main():
    """Embed every image in faces_clean.csv and save the result."""
    raise NotImplementedError("Embedding extraction is not implemented yet.")

if __name__ == "__main__":
    main()