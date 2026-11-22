# Facial Verification for Customer Onboarding — ENSF 611 Group 8

Comparing machine learning models for 1:1 facial verification. Given two face
images, decide whether they show the same person or different people.
The business context is a fintech company verifying a new customer's selfie
against an existing photo during KYC onboarding.

## Team

| Member | Role / Main responsibilities |
|---|---|
| Huzayfa Abid | Repo setup, feature extraction, pair construction, SVM |
| Dylan Bowersock | TBD |
| Varsy Gevorkyan | Data: dataset sourcing, cleaning, EDA |
| Eric Godin | TBD |
| Zainulabdeen Jelani | TBD |

## Repository structure

```
.
├── data/               # NOT committed (too large for GitHub, see "Getting the data")
│   ├── raw/            # Original CASIA-WebFace download
│   ├── interim/        # Dataset index and duplicate reports from data prep
│   ├── processed/      # faces_clean.csv and the 1,000-person image subset
│   └── embeddings/     # embeddings.npy and pairs_{train,val,test}.csv
├── notebooks/          # One notebook per step that explains it and checks its output
├── src/                # Pipeline code, one module per step (run with python -m src.<module>)
├── tests/              # Automated checks
├── results/
│   ├── figures/        # ROC curves, confusion matrices, threshold plots
│   └── metrics/        # CSV/JSON tables of final results
├── reports/            # Proposal, final group report, reflections (PDFs)
├── docs/               # Meeting notes, decisions log, task distribution
├── environment-embeddings.yml
├── requirements.txt
└── README.md
```

## Setup

There are two environments:

| Environment | Used for | Install |
|---|---|---|
| `requirements.txt` (`.venv`) | Data preparation, pair construction, model training, evaluation (everyone) | `pip install -r requirements.txt` (on Colab, once per session) |
| `environment-embeddings.yml` (`faceverif-emb`) | Feature extraction (only needed to rerun it) | see below |

```bash
git clone https://github.com/hzyfaa/Facial-Verification-for-Customer-Onboarding.git
cd Facial-Verification-for-Customer-Onboarding
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
nbstripout --install             # run once per clone
```

`nbstripout --install` removes notebook outputs automatically when you commit,
so personal paths and large outputs never reach the repo.

### Feature extraction environment (only to rerun feature extraction)

Feature extraction needs PyTorch and facenet-pytorch, which require specific older package
versions, so they live in a separate conda environment:

```bash
conda env create -f environment-embeddings.yml
conda activate faceverif-emb
python -m ipykernel install --user --name faceverif-emb --display-name "Python (faceverif-emb)"
conda deactivate
```

The `ipykernel` line makes the environment selectable as a notebook kernel.

**Notebook kernels:** `02_feature_extraction.ipynb` uses **Python (faceverif-emb)**.
Every other notebook uses **`.venv`**. If a notebook says `No module named 'torch'`,
the wrong kernel is selected. Don't install torch into `.venv`.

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

Run these steps in order, from the repository root. Each step reads the previous step's output.

| Step | Command | Environment | Output |
|---|---|---|---|
| 1. Data preparation | `python -m src.data_preparation` | `.venv` | `data/processed/faces_clean.csv` + image subset |
| 2. Feature extraction | `python -m src.feature_extraction` | `faceverif-emb` | `data/embeddings/embeddings.npy` |
| 3. Pair construction | `python -m src.pair_construction` | `.venv` | `data/embeddings/pairs_{train,val,test}.csv` |
| 4. Model training and tuning | `04_model_training_tuning.ipynb` (*TODO*) | `.venv` | (*TODO*) |
| 5. Evaluation | `05_evaluation.ipynb` (*TODO*) | `.venv` | (*TODO*) |

Each step has a notebook in `notebooks/` that explains it and checks its output.
The output formats are described in each module's docstring.

### Running the tests

```bash
python -m pytest tests -v
```

Use `python -m pytest` rather than plain `pytest`, so that `src` can be imported.
Tests that need data files you haven't created yet are skipped, not failed.

## Branching workflow

- `main` is always runnable. No direct pushes; changes go through Pull Requests.
- Create a branch per task: `feature/<short-description>` or `fix/<short-description>`.
- At least one teammate reviews each PR before merge.
- Notebook outputs are stripped automatically on commit (`nbstripout --install`, see Setup).
  Save figures you want to keep to `results/figures/` instead.

## References

1. FINTRAC, "Methods to verify the identity of persons and entities."
2. Yi et al., CASIA-WebFace, Kaggle.
3. V. Patel, "Face Recognition Dataset," Kaggle, 2021.
4. timesler, facenet-pytorch, GitHub. https://github.com/timesler/facenet-pytorch

All external code and data are cited in the notebooks where they are used.