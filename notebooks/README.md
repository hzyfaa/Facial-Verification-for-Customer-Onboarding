# Notebooks

Each step's code lives in `src/` and is run from the terminal (see "How to run"
in the main README). 

| Notebook | Step | Kernel |
|---|---|---|
| `02_feature_extraction.ipynb` | Feature extraction | Python (faceverif-emb) |
| `03_pair_construction.ipynb` | Pair construction | `.venv` |
| `04_model_training_tuning.ipynb` | Model training and tuning (planned) | `.venv` |
| `05_evaluation.ipynb` | Final evaluation (planned) | `.venv` |

Data preparation has no notebook. It runs as `python -m src.data_preparation`.

Each notebook should:
- begin with a short markdown cell stating what it does, what it needs as input,
  and what it produces as output
- start with the standard setup cell (copy it from an existing notebook), which makes
  `src/` importable from any folder and reloads `src/` changes automatically