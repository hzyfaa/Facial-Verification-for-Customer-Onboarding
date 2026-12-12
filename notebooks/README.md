# Notebooks

Each step's code lives in `src/` and is run from the terminal (see "How to run"
in the main README). The notebooks explain each step and check its output.
Outputs are stripped from the notebooks in this repository. To see them, open the
executed HTML copies in `reports/notebooks/`. Download a file and open it in a browser.

| Notebook | Step | Kernel |
|---|---|---|
| `02_feature_extraction.ipynb` | Feature extraction | Python (faceverif-emb) |
| `03_pair_construction.ipynb` | Pair construction | `.venv` |
| `04_logistic_regression.ipynb` | Logistic regression + cosine baseline | `.venv` |
| `05_svm.ipynb` | SVM (RBF) | `.venv` |
| `06_random_forest.ipynb` | Random Forest tuning + validation/test score exports | `.venv` |
| `07_model_comparison.ipynb` | Test metrics, ROC curves and confusion matrices for all models | `.venv` |
| `08_two_threshold_analysis.ipynb` | Accept / review / reject thresholds and validation/test rates | `.venv` |

Data preparation has no notebook. It runs as `python -m src.data_preparation`.

Each notebook:
- begins with a short Markdown cell stating what it does, what it needs as input,
  and what it produces as output
- starts with the same setup cell, which makes `src/` importable from any folder
  and reloads `src/` changes automatically

## Model notebooks

`06_random_forest.ipynb` compares eight parameter combinations using validation
ROC-AUC, records the baseline and selected parameters in `results/metrics/rf_tuning.csv`,
and saves the selected model's validation and test scores as `rf_val.csv` and
`rf_test.csv`. Models are fitted on training pairs only; test pairs are loaded
after parameter selection. Final test metrics are computed in the comparison notebook.

Model notebooks load their inputs and save their scores with `src/model_data.py`.
This way every model uses the same features, and the comparison notebooks can read
every model's results the same way.

```
from src.model_data import load_pair_features, save_predictions

X_train, y_train = load_pair_features("train")
X_val, y_val = load_pair_features("val")
X_test, y_test = load_pair_features("test")

# tune on validation, then save the final model's scores
save_predictions("svm", "val", val_scores)
save_predictions("svm", "test", test_scores)
```

- Model names: `cosine`, `logreg`, `svm`, `rf` (`MODEL_NAMES` in `src/config.py`).
- Scores: one per pair, where higher means more likely the same person,
  e.g. `model.predict_proba(X)[:, 1]` or `model.decision_function(X)`, not `model.predict(X)`.
- Only validation and test scores are saved. Thresholds are chosen on validation and
  test is used once, for final results.
- Each model was tuned using validation metrics. Final test metrics for all models are
  computed in `07_model_comparison.ipynb`, so every model is measured the same way.

## Evaluation notebooks

Run notebooks 07 and 08 in `.venv` after notebooks 04 to 06 have saved their scores.
Both choose thresholds on validation data and evaluate them on test data.

- `07_model_comparison.ipynb` saves `results/metrics/model_comparison.csv`,
  `results/figures/roc_curves.png` and `results/figures/confusion_matrices.png`.
- `08_two_threshold_analysis.ipynb` saves thresholds and error/review rates in 
`results/metrics/two_threshold_results.csv`, the review trade-off across FAR targets 
in `results/metrics/review_tradeoff.csv`, and `results/figures/decision_zones.png` 
and `results/figures/review_tradeoff.png`. Validation targets are 1% FAR and 5% FRR.
