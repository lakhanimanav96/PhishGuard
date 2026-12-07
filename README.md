# PhishGuard: explainable malicious-URL detection

[![CI](https://github.com/lakhanimanav96/PhishGuard/actions/workflows/ci.yml/badge.svg)](https://github.com/lakhanimanav96/PhishGuard/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11-blue) ![pytorch](https://img.shields.io/badge/PyTorch-CNN-ee4c2c) ![lightgbm](https://img.shields.io/badge/LightGBM-SHAP-brightgreen) ![react](https://img.shields.io/badge/React-Vite-61dafb) ![fastapi](https://img.shields.io/badge/FastAPI-009688)

PhishGuard classifies a URL as legitimate or malicious using **only the characters of the address** (it never visits the page) and explains each decision. It compares two pipelines on identical data splits: **classical ML** on 16 engineered features (Logistic Regression, Random Forest, LightGBM + SHAP) and a **character-level 1D CNN** on the raw URL. A React app and FastAPI service serve the models.

![PhishGuard result page](docs/screenshots/check_malicious.png)

## The interesting part: the benchmark is easier than it looks

The headline numbers (F1 about 0.998) are not the result. Auditing the LegitPhish data showed why, and the project is built around handling that honestly (`notebooks/01_data_exploration.ipynb`, `notebooks/02_model_evaluation.ipynb`).

| Finding | Evidence | What I did |
|---|---|---|
| **Labels are inverted** vs. the usual convention | `ClassLabel` 0 holds raw-IP / `.exe` / botnet URLs | Positive class = malicious (`is_malicious = 1 - ClassLabel`) |
| **A one-question tree is near-perfect** | Depth-1 decision tree: **F1 0.996** on the full test set | Report a trivial baseline next to every model |
| **Domain leakage** | 70% of malicious test URLs share a host with a training URL under a random split | Stratified **domain-grouped** split; asserted zero overlap |
| **The `www.` shortcut** | 99.2% of legitimate URLs start with `www.` (0.5% of malicious) | A CNN on raw URLs flags **80.5%** of legitimate homepages once `www.` is removed. The served CNN removes it, and a regression test guards it |
| **SHAP confirms the shortcut** | `path_length` and `https_flag` carry about 9 and 4.5 mean &#124;SHAP&#124;, an order of magnitude above the rest | Documented; added a "shortcut-breaker" stress set |

I report a stress set of the URLs where the "has a path means malicious" rule fails (94 test URLs), and all intervals are **95% bootstrap CIs resampling whole domains**, because rows from one domain are not independent.

## Results

Held-out test set: 14,410 URLs grouped by registered domain; malicious = positive class; threshold 0.5.

| Model | Full F1 [95% CI] | Breakers F1 [95% CI] | Breakers ROC-AUC [95% CI] |
|---|---|---|---|
| Baseline: depth-1 tree | 0.9961 [0.9917, 0.9988] | 0.484 [0.26, 0.77] | 0.500 [0.50, 0.50] |
| Logistic Regression | 0.9967 [0.9929, 0.9995] | 0.596 [0.29, 0.97] | 0.934 [0.84, 1.00] |
| Random Forest | 0.9979 [0.9942, 0.9997] | 0.602 [0.31, 0.94] | 0.964 [0.90, 1.00] |
| LightGBM | 0.9977 [0.9937, 0.9998] | 0.592 [0.31, 0.94] | 0.949 [0.87, 1.00] |
| LightGBM (no shortcut feats) | 0.9956 [0.9902, 0.9992] | 0.524 [0.26, 0.91] | 0.795 [0.67, 0.94] |
| Char-CNN (raw URL) | 0.9987 [0.9974, 0.9996] | 0.750 [0.56, 0.92] | 0.957 [0.92, 0.99] |
| Char-CNN | 0.9962 [0.9919, 0.9988] | 0.496 [0.24, 0.82] | 0.886 [0.79, 0.98] |
| Char-CNN (scheme + www stripped) | 0.9969 [0.9926, 0.9994] | 0.514 [0.25, 0.87] | 0.502 [0.32, 0.94] |

![model comparison](docs/model_comparison.png)

How to read this:
- On the full test set all models land within each other's confidence intervals. The classical models and the baseline are statistically indistinguishable from each other, which is the honest conclusion of this dataset.
- The raw-URL CNN has the best point estimate, but it relies on the `www.` prefix. With `www.` removed (**the served CNN**) it drops to the level of the baseline.
- LightGBM gives the verdict (top-tier F1 with only 2 missed threats out of 9,070, and it is the model SHAP explains; Random Forest scores nominally the same). 33 of its 39 false positives are one domain (`youtube.com`): legitimate URLs with paths are almost absent from the training data.
- Removing the five shortcut features from LightGBM lowers stress-set AUC from 0.95 to 0.80, so these features matter on hard cases.

## How it works

```mermaid
flowchart LR
  A[Raw URL] --> B[Feature extraction<br/>16 lexical features]
  A --> C[Char tokenizer<br/>www. removed]
  B --> D[LightGBM<br/>verdict + SHAP]
  C --> E[1D CNN<br/>second opinion]
  D --> F{FastAPI}
  E --> F
  F --> G[React app]
```

- The **verdict** is LightGBM's probability; the **CNN** is a second opinion. If they disagree the UI shows *Uncertain*.
- `ml/features/url_features.py` re-implements the 16 CSV features. They were reverse-engineered from the dataset and are tested to match the CSV on **15 of 16 features exactly and one with a single mismatch in about 100k rows**, so inference sees the same features as training.

## Quick start

```bash
git clone https://github.com/lakhanimanav96/PhishGuard && cd PhishGuard
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Put the LegitPhish CSV at `data/raw/url_features_extracted1.csv` (see `data/README.md`), then:

```bash
python -m ml.preprocessing.clean_data     # clean + label fix
python -m ml.preprocessing.split_data     # domain-grouped 70/15/15 split
python -m ml.training.train_classical     # LR, RF, LightGBM, ablations
python -m ml.training.train_cnn           # 3 CNN variants (about 3 min on CPU)
python -m ml.models.model_comparison      # CIs, figures, docs/results_table.md
python -m ml.explainability.shap_explainer
pytest tests -q
```

Trained serving artifacts (`artifacts/cnn.pt`, `lightgbm_model.txt`, ...) are committed, so you can skip training and run the app directly.

### Run the app

```bash
# 1) API
uvicorn backend.main:app --port 8000          # docs at http://localhost:8000/docs

# 2a) React dev server (hot reload, proxies /api to :8000)
cd frontend && npm install && npm run dev      # http://localhost:5173

# 2b) or serve the built React app from FastAPI
cd frontend && npm install && npm run build && cd ..
uvicorn backend.main:app --port 8000           # http://localhost:8000
```

### Docker

```bash
docker compose up --build                      # http://localhost:8000
```

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/predict` `{"url": "...", "explain": true}` | Verdict, both model scores, SHAP factors, features, notes |
| `POST /api/predict/batch` `{"urls": [...]}` | Up to 500 URLs; duplicates removed |
| `POST /api/predict/batch.csv` | Same, returned as CSV |
| `GET /api/metrics`, `/api/shap-importance`, `/api/model-info`, `/api/health` | Evaluation results, global SHAP, limitations |

## Project structure

```
PhishGuard/
├── data/                 README only; CSVs are not committed
├── notebooks/            01 data audit · 02 evaluation, error analysis, www experiment
├── ml/
│   ├── preprocessing/    clean_data.py · split_data.py (domain-grouped, leak-checked)
│   ├── features/         url_features.py (16 features, tested against the CSV)
│   ├── models/           cnn.py · model_comparison.py (clustered bootstrap CIs)
│   ├── training/         train_classical.py · train_cnn.py (bucketed batches, resumable)
│   ├── evaluation/       evaluate.py (shared metrics)
│   └── explainability/   shap_explainer.py
├── backend/              FastAPI: routes/ services/ schemas/
├── frontend/             React + Vite: Check, Batch, Performance, About
├── tests/                features · models · API (20 tests)
├── artifacts/            serving models + evaluation JSON
├── docs/                 figures, results table, screenshots
├── deploy/               Hugging Face Space helper
├── .github/workflows/    CI: pytest + frontend build
└── Dockerfile · docker-compose.yml · requirements*.txt
```

## Deploy free on Hugging Face Spaces

1. Create a Space at huggingface.co/new-space with SDK **Docker** (blank).
2. Create a write-access token in your HF settings.
3. Run `bash deploy/push_to_hf_space.sh <hf-username> <space-name>` (Git Bash on Windows) and paste the token as the password.

The script pushes only what the image needs, plus a Space README, so your GitHub README is untouched.

## Limitations and future work

- **Dataset bias is the main limit.** Legitimate URLs are almost all bare homepages and malicious ones almost all have paths, so legitimate deep links (video, forum pages) are often flagged. The fix is more data: a supplementary set of legitimate URLs with paths (for example a Tranco or Common Crawl sample), then re-run the same pipeline.
- The malicious class mixes malware-distribution URLs with phishing, so this is *malicious-URL* detection rather than phishing-only.
- The stress set has 94 URLs, so model rankings there are not statistically reliable. Neural models use a single seed.
- Lexical URL analysis only: no page content, WHOIS, certificate or reputation signals.
- Not a security product. Do not rely on it as sole protection.

## Credits

Dataset: LegitPhish. Built with scikit-learn, LightGBM, SHAP, PyTorch, FastAPI, React and Vite.
