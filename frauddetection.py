"""Credit Card Fraud Detection using Unsupervised Anomaly Detection.

Compares Isolation Forest, Local Outlier Factor (LOF), One-Class SVM, and an
optional Keras Autoencoder on imbalanced credit card transaction data.

Usage:
    python frauddetection.py --data-csv creditcard.csv
    python frauddetection.py --data-csv creditcard.csv --train-normal-only
    python frauddetection.py --data-csv creditcard.csv --include-autoencoder
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.manifold import TSNE
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline, make_pipeline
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


def _build_numeric_preprocessor() -> Pipeline:
    """Create a leakage-free median imputer + standard scaler pipeline."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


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

    target_values = set(df[TARGET_COL].dropna().unique().tolist())
    if not target_values.issubset({0, 1}) or not target_values:
        raise ValueError(f"Expected binary target '{TARGET_COL}' in {{0, 1}}, got {sorted(target_values)}")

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
    """Compute aligned ROC-AUC, Average Precision, Precision@K, and optional reports."""
    y_arr = np.asarray(y_true)
    has_both_classes = len(np.unique(y_arr)) == 2
    roc_auc = float(roc_auc_score(y_arr, scores)) if has_both_classes else float("nan")
    avg_precision = float(average_precision_score(y_arr, scores)) if has_both_classes else float("nan")
    effective_k = min(k, len(scores))
    prec_at_k = compute_precision_at_k(y_arr, scores, k=k)

    # Use a fixed column name across all models even when subset size < requested k.
    result: dict[str, Any] = {
        "Model": model_name,
        "ROC_AUC": roc_auc,
        "AP": avg_precision,
        "Precision_at_K": prec_at_k,
        "K_Used": effective_k,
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
) -> tuple[np.ndarray, np.ndarray, pd.Series, pd.Series, Pipeline]:
    """Split raw data first, then fit median imputation + StandardScaler on X_train only."""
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

    preprocessor = _build_numeric_preprocessor()
    X_train_scaled = preprocessor.fit_transform(X_train_raw)
    X_test_scaled = preprocessor.transform(X_test_raw)
    return X_train_scaled, X_test_scaled, y_train, y_test, preprocessor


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


def save_evaluation_curves_plot(
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    no_show: bool = True,
) -> Path:
    """Save side-by-side ROC and Precision-Recall curves for all evaluated models."""
    plt = _get_pyplot(no_show)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for name, (y_true, scores) in curve_data.items():
        y_arr = np.asarray(y_true)
        if len(np.unique(y_arr)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y_arr, scores)
        roc_auc = roc_auc_score(y_arr, scores)
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={roc_auc:.3f})")

        precision, recall, _ = precision_recall_curve(y_arr, scores)
        ap = average_precision_score(y_arr, scores)
        axes[1].plot(recall, precision, linewidth=2, label=f"{name} (AP={ap:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random")
    axes[0].set_title("ROC Curves", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(True, alpha=0.3)
    if axes[0].has_data():
        axes[0].legend(fontsize=9)

    axes[1].set_title("Precision-Recall Curves", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(True, alpha=0.3)
    if axes[1].has_data():
        axes[1].legend(fontsize=9)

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


def _select_training_matrix(
    X_train: np.ndarray,
    y_train: pd.Series,
    train_normal_only: bool,
) -> np.ndarray:
    """Optionally restrict model fitting to normal (Class == 0) transactions."""
    if not train_normal_only:
        return X_train
    normal_mask = np.asarray(y_train) == 0
    if not np.any(normal_mask):
        raise ValueError("Cannot use train_normal_only=True when training split has no normal rows.")
    return X_train[normal_mask]


def evaluate_isolation_forest(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    alert_percentile: float = 99.8,
    random_state: int = 42,
    top_k: int = 100,
    train_normal_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train and evaluate Isolation Forest on anomaly scores."""
    if not 0.0 < alert_percentile < 100.0:
        raise ValueError(f"alert_percentile must be between 0 and 100, got {alert_percentile}")

    fit_X = _select_training_matrix(X_train, y_train, train_normal_only)
    contamination = compute_contamination(y_train)
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(fit_X)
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
    train_normal_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray, pd.Series]:
    """Train and evaluate One-Class SVM on bounded subsets for tractable runtime."""
    if train_subset_size <= 0:
        raise ValueError(f"train_subset_size must be positive, got {train_subset_size}")
    if test_subset_size <= 0:
        raise ValueError(f"test_subset_size must be positive, got {test_subset_size}")

    fit_X = _select_training_matrix(X_train, y_train, train_normal_only)
    X_train_small = fit_X[: min(train_subset_size, len(fit_X))]
    test_limit = min(test_subset_size, len(X_test))
    X_test_small = X_test[:test_limit]
    y_test_small = y_test.iloc[:test_limit]

    nu = compute_contamination(y_train)
    ocsvm = OneClassSVM(nu=nu, kernel="rbf", gamma="auto")
    ocsvm.fit(X_train_small)
    scores = -ocsvm.decision_function(X_test_small)
    metrics = _compute_binary_metrics("One-Class SVM", y_test_small, scores, k=top_k)
    return metrics, scores, y_test_small


def evaluate_autoencoder(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: pd.Series,
    epochs: int = 20,
    batch_size: int = 256,
    random_state: int = 42,
    top_k: int = 100,
    y_train: pd.Series | None = None,
    train_normal_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train and evaluate a Keras dense autoencoder using reconstruction MSE.

    Requires optional TensorFlow installation (`pip install -r requirements-optional.txt`).
    """
    if epochs <= 0:
        raise ValueError(f"epochs must be positive, got {epochs}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    fit_X = (
        _select_training_matrix(X_train, y_train, train_normal_only)
        if train_normal_only and y_train is not None
        else X_train
    )
    if len(fit_X) < 2:
        raise ValueError("Need at least 2 training samples to train the autoencoder.")

    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models
    except ImportError as exc:
        raise ImportError(
            "TensorFlow is required for --include-autoencoder. "
            "Install it with: pip install -r requirements-optional.txt"
        ) from exc

    tf.keras.utils.set_random_seed(random_state)
    input_dim = fit_X.shape[1]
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
        fit_X,
        fit_X,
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
    train_normal_only: bool = False,
    skip_projections: bool = False,
    skip_plots: bool = False,
    no_show: bool = True,
) -> pd.DataFrame:
    """Run the full unsupervised fraud detection evaluation pipeline."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(data_csv)

    X_train, X_test, y_train, y_test, _ = split_and_scale(
        df, test_size=test_size, random_state=random_state
    )

    if not skip_projections and not skip_plots:
        feature_cols = [c for c in df.columns if c not in ("Time", TARGET_COL)]
        if feature_cols:
            proj_scaled = _build_numeric_preprocessor().fit_transform(df[feature_cols])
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
    curve_data: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    iso_metrics, iso_scores = evaluate_isolation_forest(
        X_train,
        X_test,
        y_train,
        y_test,
        alert_percentile=alert_percentile,
        random_state=random_state,
        top_k=top_k,
        train_normal_only=train_normal_only,
    )
    results.append(iso_metrics)
    curve_data["Isolation Forest"] = (np.asarray(y_test), iso_scores)

    lof_metrics, lof_scores = evaluate_lof(X_test, y_train, y_test, top_k=top_k)
    results.append(lof_metrics)
    curve_data["Local Outlier Factor"] = (np.asarray(y_test), lof_scores)

    ocsvm_metrics, ocsvm_scores, ocsvm_y_test = evaluate_ocsvm(
        X_train,
        X_test,
        y_train,
        y_test,
        train_subset_size=ocsvm_train_size,
        test_subset_size=ocsvm_test_size,
        top_k=top_k,
        train_normal_only=train_normal_only,
    )
    results.append(ocsvm_metrics)
    curve_data["One-Class SVM"] = (np.asarray(ocsvm_y_test), ocsvm_scores)

    if include_autoencoder:
        ae_metrics, ae_scores = evaluate_autoencoder(
            X_train,
            X_test,
            y_test,
            epochs=autoencoder_epochs,
            random_state=random_state,
            top_k=top_k,
            y_train=y_train,
            train_normal_only=train_normal_only,
        )
        results.append(ae_metrics)
        curve_data["Autoencoder"] = (np.asarray(y_test), ae_scores)

    if not skip_plots:
        save_evaluation_curves_plot(curve_data, output_dir / "roc_pr_curves.png", no_show=no_show)

    comparison_df = pd.DataFrame(results).sort_values(
        by=["AP", "ROC_AUC"], ascending=False, na_position="last"
    ).reset_index(drop=True)
    comparison_path = output_dir / "model_comparison.csv"
    comparison_df.to_csv(comparison_path, index=False)

    best_model = str(comparison_df.loc[0, "Model"])
    metadata = {
        "rows_total": len(df),
        "fraud_rate": float(df[TARGET_COL].mean()),
        "test_size": test_size,
        "random_state": random_state,
        "train_normal_only": train_normal_only,
        "alert_percentile": alert_percentile,
        "top_k": top_k,
        "best_model_by_ap": best_model,
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    LOGGER.info("Saved model comparison to %s\n%s", comparison_path, comparison_df.to_string(index=False))
    LOGGER.info("Best model by Average Precision (PR-AUC): %s", best_model)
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
    parser.add_argument("--train-normal-only", action="store_true", help="Fit Isolation Forest, One-Class SVM, and Autoencoder on Class==0 rows only")
    parser.add_argument("--include-autoencoder", action="store_true", help="Also train the optional Keras Autoencoder (requires TensorFlow)")
    parser.add_argument("--autoencoder-epochs", type=int, default=20, help="Epochs for the optional Keras Autoencoder")
    parser.add_argument("--skip-projections", action="store_true", help="Skip generating PCA and t-SNE charts")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating all PNG charts")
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
        train_normal_only=args.train_normal_only,
        skip_projections=args.skip_projections,
        skip_plots=args.skip_plots,
        no_show=not args.show,
    )


if __name__ == "__main__":
    main()
