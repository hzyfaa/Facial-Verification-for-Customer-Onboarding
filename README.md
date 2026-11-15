# Facial Verification for Customer Onboarding — ENSF 611 Group 8

Comparing machine learning models for 1:1 facial verification. Given two face
images, decide whether they show the same person or different people.
The business context is a fintech company verifying a new customer's selfie
against an existing photo during KYC onboarding.

## Team

| Member | Role / Main responsibilities |
|---|---|
| Huzayfa Abid | TBD |
| Dylan Bowersock | TBD |
| Varsy Gevorkyan | TBD |
| Eric Godin | TBD |
| Zainulabdeen Jelani | TBD |

## Repository structure

```
.
├── data/
│   ├── raw/            # Original downloaded images (NOT committed — see below)
│   ├── processed/      # Cleaned / cropped images (NOT committed)
│   └── embeddings/     # Saved embeddings + pair files (small; may be committed)
├── notebooks/          # Numbered notebooks that run the workflow in order
├── src/                # Reusable Python modules imported by the notebooks
├── tests/              # Quick sanity tests (e.g., no identity leakage between splits)
├── results/
│   ├── figures/        # ROC curves, confusion matrices, threshold plots
│   └── metrics/        # CSV/JSON tables of final results
├── reports/            # Proposal, final group report, reflections (PDFs)
├── docs/               # Meeting notes, decisions log, task distribution
├── requirements.txt
└── README.md
```

## Setup

There are two environments:

| Environment | Used for | Install |
|---|---|---|
| `requirements.txt` | Pair construction, model training, evaluation (everyone) | Colab: already installed. Locally: `pip install -r requirements.txt` |
| `environment-embeddings.yml` | Feature extraction only (one person runs it once) | `conda env create -f environment-embeddings.yml` |

```bash
git clone https://github.com/hzyfaa/Facial-Verification-for-Customer-Onboarding.git
cd Facial-Verification-for-Customer-Onboarding
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install             # run once per clone
```

## Getting the data

Image data is not stored in this repository (too large for GitHub).

1. Download the dataset from Kaggle: <link to be confirmed>
2. Place it in `data/raw/` following the layout described in
   `notebooks/01_data_preparation.ipynb`.

## How to run

Run the notebooks in the following order:

| Notebook | Purpose |
|---|---|
| `01_data_preparation.ipynb` | Inspect, clean, and split identities |
| `02_feature_extraction.ipynb` | Compute 512-d embeddings (slow step; results cached) |
| `03_pair_construction.ipynb` | Build balanced matching / non-matching pairs |
| `04_model_training_tuning.ipynb` | Train and tune all models on train/val |
| `05_evaluation.ipynb` | Final test-set evaluation, thresholds, figures |

## Branching workflow

- `main` is always runnable. No direct pushes; changes go through Pull Requests.
- Create a branch per task: `feature/<short-description>` or `fix/<short-description>`.
- At least one teammate reviews each PR before merge.
- Clear notebook outputs before committing unless the output is the deliverable.

## References

1. FINTRAC, "Methods to verify the identity of persons and entities."
2. Yi et al., CASIA-WebFace, Kaggle.
3. V. Patel, "Face Recognition Dataset," Kaggle, 2021.
4. timesler, facenet-pytorch, GitHub. https://github.com/timesler/facenet-pytorch

All external code and data are cited in the notebooks where they are used.