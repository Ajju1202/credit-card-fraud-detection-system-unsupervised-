# Credit Card Fraud Detection using Unsupervised Learning

This project explores multiple unsupervised anomaly detection techniques to detect fraudulent credit card transactions on a highly imbalanced dataset.

## Dataset

- 284,807 transactions (in the full Kaggle dataset)
- 492 fraud cases (~0.17%)
- 30 features (`Time`, PCA-transformed `V1`–`V28`, and `Amount`)
- Target: `Class` (`0` = Normal, `1` = Fraud)

Dataset source: [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

> **Note:** Place the downloaded `creditcard.csv` in the project root or pass its path with `--data-csv`. *(The placeholder `creditcard.zip` currently committed in the repo is empty, so you must download `creditcard.csv` from Kaggle to run on the full dataset.)*

---

## Models Implemented

- **Isolation Forest** (`scikit-learn`)
- **Local Outlier Factor (LOF)** (`scikit-learn`, evaluated transductively on the test split)
- **One-Class SVM** (`scikit-learn`, trained/evaluated on configurable subsets)
- **Autoencoder** (optional `tensorflow.keras` neural network via `--include-autoencoder`)

---

## Evaluation Metrics

Because the dataset is extremely imbalanced, the pipeline reports:

- **ROC-AUC**
- **Average Precision (PR-AUC)** — emphasized for rare-event detection
- **Precision@K** (default `K=100`, automatically clamped on smaller datasets)
- **Confusion Matrix & Classification Report** (for Isolation Forest and LOF)

---

## Prior Results Summary

Approximate metrics recorded from the original repository notes (prior Colab run on the Kaggle dataset; re-run locally with `creditcard.csv` to reproduce exact values for your environment):

| Model | ROC-AUC | PR-AUC |
| :--- | :---: | :---: |
| Autoencoder | ~0.94 | ~0.31 |
| Isolation Forest | ~0.95 | ~0.16 |
| One-Class SVM | ~0.94 | ~0.10 |
| LOF | ~0.53 | ~0.004 |

---

## Installation

```bash
git clone https://github.com/Ajju1202/credit-card-fraud-detection-system-unsupervised-.git
cd credit-card-fraud-detection-system-unsupervised-
pip install -r requirements.txt
```

To enable the optional Keras Autoencoder:

```bash
pip install -r requirements-optional.txt
```

---

## How to Run

Run the core anomaly detection pipeline (Isolation Forest, LOF, One-Class SVM) plus 2D PCA & t-SNE projections:

```bash
python frauddetection.py --data-csv creditcard.csv
```

Include the optional Keras Autoencoder:

```bash
python frauddetection.py --data-csv creditcard.csv --include-autoencoder --autoencoder-epochs 20
```

Useful CLI options:

```bash
python frauddetection.py \
  --data-csv creditcard.csv \
  --output-dir outputs \
  --test-size 0.25 \
  --random-state 42 \
  --ocsvm-train-size 20000 \
  --ocsvm-test-size 10000 \
  --alert-percentile 99.8 \
  --top-k 100
```

By default, charts are rendered headlessly and saved under `outputs/`:
- `outputs/pca_2d.png`
- `outputs/tsne_2d.png`
- `outputs/model_comparison.csv`

Pass `--show` to open interactive chart windows, or `--skip-projections` to skip PCA/t-SNE plotting.

---

## Running Tests & Lint

The test suite uses small synthetic imbalanced datasets so it runs completely offline without `creditcard.csv` or TensorFlow:

```bash
pip install pytest ruff
python -m py_compile frauddetection.py tests/test_frauddetection.py
ruff check frauddetection.py tests/test_frauddetection.py
pytest -v
```

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml      # GitHub Actions syntax, lint, and test workflow
├── tests/test_frauddetection.py  # Offline pytest unit and smoke tests
├── frauddetection.py             # Modular, leakage-free anomaly detection CLI
├── requirements.txt              # Core Python dependencies
├── requirements-optional.txt     # Optional TensorFlow dependency for Autoencoder
├── pyproject.toml                # pytest and ruff configuration
├── .gitignore                    # Excludes caches, virtualenvs, secrets, and outputs/
├── LICENSE
└── README.md
```
