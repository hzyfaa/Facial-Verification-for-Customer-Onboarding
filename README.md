# Facial Verification for Customer Onboarding — ENSF 611 Group 8

Comparing machine learning models for 1:1 facial verification. Given two face
images, decide whether they show the same person or different people.
The business context is a fintech company verifying a new customer's selfie
against an existing photo during KYC onboarding.

[View our project presentation here](https://drive.google.com/file/d/1Ayn2THt_1IJM1kJiwrCwnZyKx30r8iSY/view?usp=sharing)

## Team

| Member | Role / Main responsibilities |
|---|---|
| Huzayfa Abid | Repo setup, Feature extraction (embeddings), Pair construction, Model comparison, Two-threshold analysis |
| Dylan Bowersock | Logistic Regression + cosine baseline |
| Varsy Gevorkyan | Data: dataset sourcing, cleaning, EDA |
| Eric Godin | SVM (RBF), Lead Presentation Design |
| Zainulabdeen Jelani | Random Forest, Two-threshold analysis, Evaluation, Video Editing |

## Repository structure

```
.
├── data/               # NOT committed (too large for GitHub, see "Getting the data")
│   ├── raw/            # Original CASIA-WebFace download
│   ├── interim/        # Dataset index and duplicate reports from data prep
│   ├── processed/      # faces_clean.csv and the 1,000-person image subset
│   ├── embeddings/     # embeddings.npy and pairs_{train,val,test}.csv
│   └── shared/         # Dataset zips made by src.shared_data
├── notebooks/          # One notebook per step that explains it and checks its output
├── src/                # Pipeline code, one module per step (run with python -m src.<module>)
├── tests/              # Automated checks (pytest)
├── results/
│   ├── predictions/    # Each model's scores: <model>_<split>.csv (see src/model_data.py)
│   ├── figures/        # ROC curves, confusion matrices, decision zones, review trade-off
│   └── metrics/        # CSV tables of final results
├── reports/            # Final group report (PDF)
│   └── notebooks/      # Executed copies of the notebooks, with outputs (HTML)
├── docs/               # Decisions log (decisions and deviations from the proposal)
├── environment-embeddings.yml
├── requirements.txt
└── README.md
```

## Setup

There are two environments:

| Environment | Used for | Install |
|---|---|---|
| `requirements.txt` (`.venv`) | Data preparation, pair construction, model training, evaluation | `pip install -r requirements.txt` (on Colab, once per session) |
| `environment-embeddings.yml` (`faceverif-emb`) | Feature extraction (only needed to rerun it) | see below |

Requires Python 3.10–3.12 (the pinned NumPy 1.x has no builds for Python 3.13 or newer).

```bash
git clone https://github.com/hzyfaa/Facial-Verification-for-Customer-Onboarding.git
cd Facial-Verification-for-Customer-Onboarding
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Notebooks in this repository show code only. Outputs are removed automatically on commit
(see [Development workflow](#development-workflow)). To see the outputs, download the HTML copies
in `reports/notebooks/` and open them in a browser, or run the notebooks yourself after getting the data.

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

Data is not stored in this repository (too large for GitHub). There are two ways to get it.

### Option A: download the shared dataset used in this project (recommended)

The data used for all results in this repository is attached to the
[latest release](https://github.com/hzyfaa/Facial-Verification-for-Customer-Onboarding/releases/latest)
as `faceverif-dropbox-2026-11-23.zip` (~150 MB). It contains the 20,000 face images
(1,000 people x 20 images from CASIA-WebFace), `faces_clean.csv`, `embeddings.npy` and the three pair files.

You don't need a Kaggle account. Steps 4 to 8 in [How to run](#how-to-run) also don't need the
feature extraction environment, because the embeddings are included.

1. Download the newest `faceverif-dropbox-2026-11-23.zip` from the latest release (under **Assets**).
2. From the repository root, with `.venv` active, run:
   ```bash
   python -m src.shared_data unpack <path to the downloaded zip>
   ```
   This puts every file in the right place and checks they are complete and consistent. Expect:
   ```
   Extracted 20005 files from faceverif-dropbox-2026-11-23.zip
   passed: all data files present and consistent
   ```
3. Optional tests:
   - Run: `python -m pytest tests -v`. This checks every rule of the pair files.

Don't extract the zip by hand. On Windows, "Extract All" adds an extra folder, so the files end up
in the wrong place.

### Option B: rebuild everything from Kaggle

Download the [CASIA-WebFace dataset](https://www.kaggle.com/datasets/debarghamitraroy/casia-webface)
and run every step yourself. Steps 1 and 2 below cover data preparation. After that, run feature
extraction and pair construction as described in [How to run](#how-to-run).

#### 1. Set up your Kaggle API token (one time per computer)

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

   Use your **own** token, and never commit it to a repository.

#### 2. Download the dataset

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
| 4. Logistic regression + cosine baseline | `04_logistic_regression.ipynb` | `.venv` | `results/predictions/{logreg,cosine}_{val,test}.csv` |
| 5. SVM (RBF) | `05_svm.ipynb` | `.venv` | `results/predictions/svm_{val,test}.csv` |
| 6. Random Forest | `06_random_forest.ipynb` | `.venv` | `results/predictions/rf_{val,test}.csv`, `results/metrics/rf_tuning.csv` |
| 7. Model comparison | `07_model_comparison.ipynb` | `.venv` | `results/metrics/model_comparison.csv`, ROC curves and confusion matrices in `results/figures/` |
| 8. Two-threshold analysis | `08_two_threshold_analysis.ipynb` | `.venv` | `results/metrics/{two_threshold_results,review_tradeoff}.csv`, decision zones and review trade-off figures in `results/figures/` |

Each step has a notebook in `notebooks/` that explains it and checks its output.
The output formats are described in each module's docstring.  
Steps 4 to 8 are notebooks. Model notebooks load their inputs and save their scores
with `src/model_data.py` (see `notebooks/README.md`).

### Evaluation

After saving all model scores, run notebooks 07 and 08. They select thresholds on
validation data and apply them unchanged to test data. Notebook 07 saves comparison
metrics, ROC curves and confusion matrices. Notebook 08 saves accept/review/reject
results, targeting 1% false acceptance and 5% false rejection on validation;
test rates may differ. See `notebooks/README.md` for output paths.

### Packaging the dataset for the submission

Run:

```bash
python -m src.shared_data pack --with-images
```

to create `data/shared/faceverif-dropbox-YYYY-MM-DD.zip`. This includes the data files plus the 20,000 face
images listed in `faces_clean.csv`. With it, feature extraction and pair construction can be rerun
without a Kaggle account. The zip attached to the latest release was made this way
(see [Getting the data](#getting-the-data)).

### Running the tests

```bash
python -m pytest tests -v
```

Use `python -m pytest` rather than plain `pytest`, so that `src` can be imported.
Tests that need data files you haven't created yet are skipped, not failed.

## Development workflow

- Each task was developed on its own branch (e.g. `feature/<short-description>`) and merged
  into `main` through a pull request, which teammates reviewed.
- Notebook outputs were stripped automatically on commit with `nbstripout` (`nbstripout --install`,
  once per clone), so figures worth keeping were saved to `results/figures/`.

## References

1. FINTRAC, "Methods to verify the identity of persons and entities." https://fintrac-canafe.canada.ca/guidance-directives/client-clientele/Guide11/11-eng
2. Yi et al., CASIA-WebFace, Kaggle. https://www.kaggle.com/datasets/debarghamitraroy/casia-webface
3. Cao et al., "VGGFace2: A dataset for recognising faces across pose and age," 2018. (Dataset the pretrained weights were trained on.)
4. timesler, facenet-pytorch, GitHub. https://github.com/timesler/facenet-pytorch
   (pretrained InceptionResNetV1 with VGGFace2 weights, `src/feature_extraction.py`)

## Use of AI
| Team Member | LLM Used | Disclosure on how AI was used | 
| -- | -- | -- | 
| Dylan Bowersock | CoPilot | AI was primarily used help coordinate and implement functionality from the modules used (sckit, numpy, pandas). The idea, the use of the model, and the interpretation of the results were self derived and implemeted|
