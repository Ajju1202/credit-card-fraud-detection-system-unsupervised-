"""Credit Card Fraud Detection using Unsupervised Anomaly Detection.

Compares Isolation Forest, Local Outlier Factor (LOF), One-Class SVM, and an
optional Keras Autoencoder on imbalanced credit card transaction data.

Usage:
    python frauddetection.py --data-csv creditcard.csv
    python frauddetection.py --data-csv creditcard.csv --include-autoencoder
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.manifold import TSNE
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

LOGGER = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_CSV = BASE_DIR / "creditcard.csv"
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
TARGET_COL = "Class"


def _get_pyplot(no_show: bool):
    """Return matplotlib.pyplot using a non-interactive backend when saving only."""
    if no_show and matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def load_dataset(csv_path: Path = DEFAULT_DATA_CSV) -> pd.DataFrame:
    """Load and validate the credit card transactions CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. Download creditcard.csv from "
            "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and pass --data-csv."
        )

    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"Dataset '{csv_path}' is empty.")
    if TARGET_COL not in df.columns:
        raise ValueError(f"Dataset '{csv_path}' is missing required target column '{TARGET_COL}'.")
    if df.shape[1] < 2:
        raise ValueError("Dataset must contain at least one feature column plus 'Class'.")

    LOGGER.info(
        "Loaded dataset: %d rows, %d cols, max nulls/col=%d, fraud fraction=%.4f",
        df.shape[0],
        df.shape[1],
        int(df.isnull().sum().max()),
        float(df[TARGET_COL].mean()),
    )
    return df


def compute_contamination(y_train: pd.Series, default: float = 0.002) -> float:
    """Compute a valid contamination/nu parameter in (0, 0.5] from training labels."""
    rate = float(np.mean(y_train))
    if rate <= 0.0:
        LOGGER.warning(
            "Training split contains no positive fraud cases; falling back to %.4f.",
            default,
        )
        return default
    return min(rate, 0.5)


def compute_precision_at_k(y_true: pd.Series | np.ndarray, scores: np.ndarray, k: int = 100) -> float:
    """Compute Precision@K for the top-k highest anomaly scores."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")
    if len(scores) == 0:
        raise ValueError("scores must not be empty")

    effective_k = min(k, len(scores))
    y_arr = np.asarray(y_true)
    top_k_idx = np.argsort(scores)[-effective_k:]
    return float(np.sum(y_arr[top_k_idx]) / effective_k)


def _compute_binary_metrics(
    model_name: str,
    y_true: pd.Series | np.ndarray,
    scores: np.ndarray,
    predictions: np.ndarray | None = None,
    k: int = 100,
) -> dict[str, Any]:
    """Compute ROC-AUC, Average Precision, Precision@K, and optional classification report."""
    y_arr = np.asarray(y_true)
    has_both_classes = len(np.unique(y_arr)) == 2
    roc_auc = float(roc_auc_score(y_arr, scores)) if has_both_classes else float("nan")
    avg_precision = float(average_precision_score(y_arr, scores)) if has_both_classes else float("nan")
    prec_at_k = compute_precision_at_k(y_arr, scores, k=k)

    result: dict[str, Any] = {
        "Model": model_name,
        "ROC_AUC": roc_auc,
        "AP": avg_precision,
        f"Precision_at_{min(k, len(scores))}": prec_at_k,
        "Samples": len(y_arr),
    }

    if predictions is not None:
        cm = confusion_matrix(y_arr, predictions, labels=[0, 1])
        LOGGER.info("%s confusion matrix:\n%s", model_name, cm)
        LOGGER.info(
            "%s classification report:\n%s",
            model_name,
            classification_report(y_arr, predictions, digits=4, zero_division=0),
        )
    return result


def split_and_scale(
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, StandardScaler]:
    """Split raw data first, then fit StandardScaler strictly on X_train to prevent leakage."""
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=stratify,
        random_state=random_state,
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler


def save_2d_projection_plot(
    coords: np.ndarray,
    labels: np.ndarray,
    title: str,
    output_path: Path,
    point_size: int = 8,
    no_show: bool = True,
) -> Path:
    """Save a 2D scatter plot colored by transaction Class."""
    plt = _get_pyplot(no_show)
    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(coords[:, 0], coords[:, 1], s=point_size, c=labels, alpha=0.7, cmap="coolwarm")
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    fig.colorbar(scatter, ax=ax, label="Class (0=Normal, 1=Fraud)")
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    if not no_show:
        plt.show()
    plt.close(fig)
    return output_path


def run_pca_projection(
    X_scaled: np.ndarray,
    y: np.ndarray,
    output_path: Path,
    sample_size: int = 10000,
    random_state: int = 0,
    no_show: bool = True,
) -> np.ndarray:
    """Compute a 2D PCA projection on a reproducible sample and save the scatter plot."""
    n_samples = min(sample_size, len(X_scaled))
    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(X_scaled), size=n_samples, replace=False)
    x_pca = PCA(n_components=2, random_state=random_state).fit_transform(X_scaled[idx])
    save_2d_projection_plot(
        x_pca,
        np.asarray(y)[idx],
        title=f"PCA 2D Projection (n={n_samples})",
        output_path=output_path,
        point_size=6,
        no_show=no_show,
    )
    return x_pca


def run_tsne_projection(
    X_scaled: np.ndarray,
    y: np.ndarray,
    output_path: Path,
    sample_size: int = 2000,
    random_state: int = 1,
    no_show: bool = True,
) -> np.ndarray:
    """Compute a 2D t-SNE projection on a small sample and save the scatter plot."""
    n_samples = min(sample_size, len(X_scaled))
    if n_samples < 3:
        raise ValueError("Need at least 3 samples to compute a t-SNE projection.")

    rng = np.random.RandomState(random_state)
    idx = rng.choice(len(X_scaled), size=n_samples, replace=False)
    perplexity = float(min(30.0, max(1.0, (n_samples - 1) / 3.0)))
    x_tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        init="pca",
        learning_rate="auto",
    ).fit_transform(X_scaled[idx])
    save_2d_projection_plot(
        x_tsne,
        np.asarray(y)[idx],
        title=f"t-SNE 2D Projection (n={n_samples})",
        output_path=output_path,
        point_size=8,
        no_show=no_show,
    )
    return x_tsne


def evaluate_isolation_forest(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    alert_percentile: float = 99.8,
    random_state: int = 42,
    top_k: int = 100,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train and evaluate Isolation Forest on anomaly scores."""
    contamination = compute_contamination(y_train)
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(X_train)
    scores = -iso.decision_function(X_test)
    threshold = float(np.percentile(scores, alert_percentile))
    preds = (scores >= threshold).astype(int)
    metrics = _compute_binary_metrics("Isolation Forest", y_test, scores, preds, k=top_k)
    return metrics, scores


def evaluate_lof(
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    n_neighbors: int = 20,
    top_k: int = 100,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate transductive Local Outlier Factor (LOF) on the test set."""
    if len(X_test) < 3:
        raise ValueError("Need at least 3 test samples for LocalOutlierFactor.")
    effective_neighbors = min(n_neighbors, len(X_test) - 1)
    contamination = compute_contamination(y_train)
    lof = LocalOutlierFactor(n_neighbors=effective_neighbors, contamination=contamination)
    lof_pred = lof.fit_predict(X_test)
    scores = -lof.negative_outlier_factor_
    binary_pred = (lof_pred == -1).astype(int)
    metrics = _compute_binary_metrics("Local Outlier Factor", y_test, scores, binary_pred, k=top_k)
    return metrics, scores


def evaluate_ocsvm(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    train_subset_size: int = 20000,
    test_subset_size: int = 10000,
    top_k: int = 100,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train and evaluate One-Class SVM on bounded subsets for tractable runtime."""
    X_train_small = X_train[: min(train_subset_size, len(X_train))]
    test_limit = min(test_subset_size, len(X_test))
    X_test_small = X_test[:test_limit]
    y_test_small = y_test.iloc[:test_limit]

    nu = compute_contamination(y_train)
    ocsvm = OneClassSVM(nu=nu, kernel="rbf", gamma="auto")
    ocsvm.fit(X_train_small)
    scores = -ocsvm.decision_function(X_test_small)
    metrics = _compute_binary_metrics("One-Class SVM", y_test_small, scores, k=top_k)
    return metrics, scores


def evaluate_autoencoder(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: pd.Series,
    epochs: int = 20,
    batch_size: int = 256,
    random_state: int = 42,
    top_k: int = 100,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train and evaluate a Keras dense autoencoder using reconstruction MSE.

    Requires optional TensorFlow installation (`pip install -r requirements-optional.txt`).
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for --include-autoencoder. "
            "Install it with: pip install -r requirements-optional.txt"
        ) from exc

    tf.keras.utils.set_random_seed(random_state)
    input_dim = X_train.shape[1]
    model = models.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.Dense(32, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(input_dim),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    model.fit(
        X_train,
        X_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=0,
    )
    reconstructed = model.predict(X_test, verbose=0)
    recon_error = np.mean((X_test - reconstructed) ** 2, axis=1)
    metrics = _compute_binary_metrics("Autoencoder", y_test, recon_error, k=top_k)
    return metrics, recon_error


def run_pipeline(
    data_csv: Path = DEFAULT_DATA_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.25,
    random_state: int = 42,
    pca_sample_size: int = 10000,
    tsne_sample_size: int = 2000,
    ocsvm_train_size: int = 20000,
    ocsvm_test_size: int = 10000,
    alert_percentile: float = 99.8,
    top_k: int = 100,
    include_autoencoder: bool = False,
    autoencoder_epochs: int = 20,
    skip_projections: bool = False,
    no_show: bool = True,
) -> pd.DataFrame:
    """Run the full unsupervised fraud detection evaluation pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(data_csv)

    X_train, X_test, y_train, y_test, _ = split_and_scale(
        df, test_size=test_size, random_state=random_state
    )

    if not skip_projections:
        feature_cols = [c for c in df.columns if c not in ("Time", TARGET_COL)]
        if feature_cols:
            proj_scaled = StandardScaler().fit_transform(df[feature_cols].to_numpy())
            y_all = df[TARGET_COL].to_numpy()
            run_pca_projection(
                proj_scaled,
                y_all,
                output_dir / "pca_2d.png",
                sample_size=pca_sample_size,
                random_state=0,
                no_show=no_show,
            )
            run_tsne_projection(
                proj_scaled,
                y_all,
                output_dir / "tsne_2d.png",
                sample_size=tsne_sample_size,
                random_state=1,
                no_show=no_show,
            )

    results: list[dict[str, Any]] = []

    iso_metrics, _ = evaluate_isolation_forest(
        X_train,
        X_test,
        y_train,
        y_test,
        alert_percentile=alert_percentile,
        random_state=random_state,
        top_k=top_k,
    )
    results.append(iso_metrics)

    lof_metrics, _ = evaluate_lof(X_test, y_train, y_test, top_k=top_k)
    results.append(lof_metrics)

    ocsvm_metrics, _ = evaluate_ocsvm(
        X_train,
        X_test,
        y_train,
        y_test,
        train_subset_size=ocsvm_train_size,
        test_subset_size=ocsvm_test_size,
        top_k=top_k,
    )
    results.append(ocsvm_metrics)

    if include_autoencoder:
        ae_metrics, _ = evaluate_autoencoder(
            X_train,
            X_test,
            y_test,
            epochs=autoencoder_epochs,
            random_state=random_state,
            top_k=top_k,
        )
        results.append(ae_metrics)

    comparison_df = pd.DataFrame(results)
    comparison_path = output_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)
    LOGGER.info("Saved model comparison to %s\n%s", comparison_path, comparison_df.to_string(index=False))
    return comparison_df


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Run unsupervised credit card fraud detection models and save evaluation outputs."
    )
    parser.add_argument("--data-csv", type=Path, default=DEFAULT_DATA_CSV, help="Path to creditcard.csv")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output folder for charts and CSV")
    parser.add_argument("--test-size", type=float, default=0.25, help="Fraction of data held out for testing")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--pca-sample-size", type=int, default=10000, help="Max sample size for PCA 2D chart")
    parser.add_argument("--tsne-sample-size", type=int, default=2000, help="Max sample size for t-SNE 2D chart")
    parser.add_argument("--ocsvm-train-size", type=int, default=20000, help="Max training subset for One-Class SVM")
    parser.add_argument("--ocsvm-test-size", type=int, default=10000, help="Max test subset for One-Class SVM")
    parser.add_argument("--alert-percentile", type=float, default=99.8, help="Score percentile threshold for Isolation Forest alerts")
    parser.add_argument("--top-k", type=int, default=100, help="K value for Precision@K")
    parser.add_argument("--include-autoencoder", action="store_true", help="Also train the optional Keras Autoencoder (requires TensorFlow)")
    parser.add_argument("--autoencoder-epochs", type=int, default=20, help="Epochs for the optional Keras Autoencoder")
    parser.add_argument("--skip-projections", action="store_true", help="Skip generating PCA and t-SNE charts")
    parser.add_argument("--show", action="store_true", help="Display plot windows interactively")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args(argv)
    run_pipeline(
        data_csv=args.data_csv,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        pca_sample_size=args.pca_sample_size,
        tsne_sample_size=args.tsne_sample_size,
        ocsvm_train_size=args.ocsvm_train_size,
        ocsvm_test_size=args.ocsvm_test_size,
        alert_percentile=args.alert_percentile,
        top_k=args.top_k,
        include_autoencoder=args.include_autoencoder,
        autoencoder_epochs=args.autoencoder_epochs,
        skip_projections=args.skip_projections,
        no_show=not args.show,
    )


if __name__ == "__main__":
    main()
