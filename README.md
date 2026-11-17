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
| Varsy Gevorkyan | Data: dataset sourcing, cleaning, EDA |
| Eric Godin | TBD |
| Zainulabdeen Jelani | TBD |

## Repository structure

```
.
├── data/
│   ├── raw/            # Original downloaded images (NOT committed — see below)
│   ├── interim/        # Dataset index and duplicate reports from data prep (NOT committed)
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
| `requirements.txt` | Pair construction, model training, evaluation (everyone) | `pip install -r requirements.txt` (on Colab, once per session) |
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

Image data is not stored in this repository (too large for GitHub). It is downloaded
automatically from Kaggle using the
[CASIA-WebFace dataset](https://www.kaggle.com/datasets/debarghamitraroy/casia-webface).

### 1. Set up your Kaggle API token (one time per computer)

1. Create a free account at [kaggle.com](https://www.kaggle.com).
2. Go to **Settings → API → Create New Token** and copy the token.
3. Save it to a file in your home folder (**not** inside this repo):

   **Mac**: with the token copied to your clipboard, run:
   ```bash
   mkdir -p ~/.kaggle
   pbpaste > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```

   **Linux**
   ```bash
   mkdir -p ~/.kaggle
   echo "PASTE_YOUR_TOKEN_HERE" > ~/.kaggle/access_token
   chmod 600 ~/.kaggle/access_token
   ```

   **Windows:** save the token as a plain text file at
   `C:\Users\<your-username>\.kaggle\access_token`.

   Each team member uses their **own** token. Never commit a token to the repo.

### 2. Download the dataset

From the repository root, with your virtual environment active:

```bash
python -m src.data_preparation
```

The first run downloads the dataset into `data/raw/casia-webface/` and indexes it, which takes a while. Later runs reuse that copy instead of downloading again.

A subset of 1000 people x 20 images (chosen with `RANDOM_SEED`) is extracted to
`data/processed/casia_subset/`, and the cleaned dataset is saved to `data/processed/faces_clean.csv`.
The crops are 112x112, so they are resized to 160x160 at the embedding step.

## How to run

Run these steps in the following order (from the repository root):

| Step | Purpose |
|---|---|
| `python -m src.data_preparation` | Download the dataset, extract the subset, remove duplicates, check crops, split identities (train/val/test), save `data/processed/faces_clean.csv` |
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