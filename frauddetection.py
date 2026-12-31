"""Credit Card Fraud Detection using Unsupervised Anomaly Detection.

Compares Isolation Forest, Local Outlier Factor (LOF), One-Class SVM, PCA
Reconstruction, and an optional Keras Autoencoder on imbalanced credit card
transaction data, persists the best inductive model bundle, and supports
standalone scoring via `--score-only`.

Usage:
    python frauddetection.py --data-csv creditcard.csv
    python frauddetection.py --data-csv creditcard.csv --train-normal-only
    python frauddetection.py --data-csv creditcard.csv --include-autoencoder
    python frauddetection.py --score-only --model-bundle outputs/best_model.joblib --data-csv creditcard.csv
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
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
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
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
INDUCTIVE_MODELS = frozenset({"Isolation Forest", "One-Class SVM", "PCA Reconstruction"})


def _get_pyplot(no_show: bool):
    """Return matplotlib.pyplot using a non-interactive backend when saving only."""
    if no_show and matplotlib.get_backend().lower() != "agg":
        matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _build_numeric_preprocessor() -> Pipeline:
    """Create a leakage-free median imputer + standard scaler pipeline."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler())


def _validate_alert_percentile(alert_percentile: float) -> None:
    """Validate that an alert percentile lies strictly inside (0, 100)."""
    if not 0.0 < alert_percentile < 100.0:
        raise ValueError(f"alert_percentile must be between 0 and 100, got {alert_percentile}")


def _score_inductive_model(model_name: str, model: Any, X_scaled: np.ndarray) -> np.ndarray:
    """Compute higher-is-more-anomalous scores for a fitted inductive model."""
    if model_name in ("Isolation Forest", "One-Class SVM"):
        return -model.decision_function(X_scaled)
    if model_name == "PCA Reconstruction":
        reconstructed = model.inverse_transform(model.transform(X_scaled))
        return np.mean((X_scaled - reconstructed) ** 2, axis=1)
    raise ValueError(f"Unsupported inductive model for scoring: {model_name}")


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
    if df[TARGET_COL].isna().any():
        raise ValueError(f"Target column '{TARGET_COL}' contains missing values.")

    target_values = set(df[TARGET_COL].unique().tolist())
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
    """Compute aligned ROC-AUC, Average Precision, Precision@K, and alert metrics."""
    y_arr = np.asarray(y_true)
    has_both_classes = len(np.unique(y_arr)) == 2
    roc_auc = float(roc_auc_score(y_arr, scores)) if has_both_classes else float("nan")
    avg_precision = float(average_precision_score(y_arr, scores)) if has_both_classes else float("nan")
    effective_k = min(k, len(scores))
    prec_at_k = compute_precision_at_k(y_arr, scores, k=k)

    # Use fixed column names across all models even when subset size < requested k.
    result: dict[str, Any] = {
        "Model": model_name,
        "ROC_AUC": roc_auc,
        "AP": avg_precision,
        "Precision_at_K": prec_at_k,
        "K_Used": effective_k,
        "Precision": float("nan"),
        "Recall": float("nan"),
        "F1": float("nan"),
        "Alerts": 0,
        "Samples": len(y_arr),
    }

    if predictions is not None:
        pred_arr = np.asarray(predictions, dtype=int)
        result["Precision"] = float(precision_score(y_arr, pred_arr, zero_division=0))
        result["Recall"] = float(recall_score(y_arr, pred_arr, zero_division=0))
        result["F1"] = float(f1_score(y_arr, pred_arr, zero_division=0))
        result["Alerts"] = int(np.sum(pred_arr))

        cm = confusion_matrix(y_arr, pred_arr, labels=[0, 1])
        LOGGER.info("%s confusion matrix:\n%s", model_name, cm)
        LOGGER.info(
            "%s classification report:\n%s",
            model_name,
            classification_report(y_arr, pred_arr, digits=4, zero_division=0),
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
    if sample_size <= 0:
        raise ValueError(f"sample_size must be positive, got {sample_size}")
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


def _fit_isolation_forest(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    alert_percentile: float = 99.8,
    random_state: int = 42,
    top_k: int = 100,
    train_normal_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray, IsolationForest, float]:
    """Fit Isolation Forest and return metrics, scores, estimator, and alert threshold."""
    _validate_alert_percentile(alert_percentile)
    fit_X = _select_training_matrix(X_train, y_train, train_normal_only)
    contamination = compute_contamination(y_train)
    iso = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        random_state=random_state,
        n_jobs=-1,
    )
    iso.fit(fit_X)
    scores = _score_inductive_model("Isolation Forest", iso, X_test)
    threshold = float(np.percentile(scores, alert_percentile))
    preds = (scores >= threshold).astype(int)
    metrics = _compute_binary_metrics("Isolation Forest", y_test, scores, preds, k=top_k)
    return metrics, scores, iso, threshold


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
    metrics, scores, _, _ = _fit_isolation_forest(
        X_train,
        X_test,
        y_train,
        y_test,
        alert_percentile=alert_percentile,
        random_state=random_state,
        top_k=top_k,
        train_normal_only=train_normal_only,
    )
    return metrics, scores


def evaluate_lof(
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    n_neighbors: int = 20,
    top_k: int = 100,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate transductive Local Outlier Factor (LOF) on the test set."""
    if n_neighbors < 1:
        raise ValueError(f"n_neighbors must be at least 1, got {n_neighbors}")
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


def _sample_subset_indices(n_total: int, subset_size: int, random_state: int) -> np.ndarray:
    """Return reproducible subset indices when n_total exceeds subset_size."""
    if n_total <= subset_size:
        return np.arange(n_total)
    rng = np.random.RandomState(random_state)
    return rng.choice(n_total, size=subset_size, replace=False)


def _fit_ocsvm(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    train_subset_size: int = 20000,
    test_subset_size: int = 10000,
    alert_percentile: float = 99.8,
    random_state: int = 42,
    top_k: int = 100,
    train_normal_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray, pd.Series, OneClassSVM, float]:
    """Fit One-Class SVM on reproducible bounded subsets and return artifacts."""
    if train_subset_size <= 0:
        raise ValueError(f"train_subset_size must be positive, got {train_subset_size}")
    if test_subset_size <= 0:
        raise ValueError(f"test_subset_size must be positive, got {test_subset_size}")
    _validate_alert_percentile(alert_percentile)

    fit_X = _select_training_matrix(X_train, y_train, train_normal_only)
    train_idx = _sample_subset_indices(len(fit_X), train_subset_size, random_state)
    test_idx = _sample_subset_indices(len(X_test), test_subset_size, random_state + 1)
    X_train_small = fit_X[train_idx]
    X_test_small = X_test[test_idx]
    y_test_small = y_test.iloc[test_idx]

    nu = compute_contamination(y_train)
    ocsvm = OneClassSVM(nu=nu, kernel="rbf", gamma="auto")
    ocsvm.fit(X_train_small)
    scores = _score_inductive_model("One-Class SVM", ocsvm, X_test_small)
    threshold = float(np.percentile(scores, alert_percentile))
    preds = (scores >= threshold).astype(int)
    metrics = _compute_binary_metrics("One-Class SVM", y_test_small, scores, preds, k=top_k)
    return metrics, scores, y_test_small, ocsvm, threshold


def evaluate_ocsvm(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    train_subset_size: int = 20000,
    test_subset_size: int = 10000,
    alert_percentile: float = 99.8,
    random_state: int = 42,
    top_k: int = 100,
    train_normal_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray, pd.Series]:
    """Train and evaluate One-Class SVM on bounded subsets for tractable runtime."""
    metrics, scores, y_test_small, _, _ = _fit_ocsvm(
        X_train,
        X_test,
        y_train,
        y_test,
        train_subset_size=train_subset_size,
        test_subset_size=test_subset_size,
        alert_percentile=alert_percentile,
        random_state=random_state,
        top_k=top_k,
        train_normal_only=train_normal_only,
    )
    return metrics, scores, y_test_small


def _fit_pca_reconstruction(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    n_components: int | None = None,
    alert_percentile: float = 99.8,
    random_state: int = 42,
    top_k: int = 100,
    train_normal_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray, PCA, float]:
    """Fit a linear PCA autoencoder baseline and score via reconstruction MSE."""
    _validate_alert_percentile(alert_percentile)
    fit_X = _select_training_matrix(X_train, y_train, train_normal_only)
    n_features = fit_X.shape[1]
    if n_components is None:
        target_components = max(1, n_features // 2)
    elif 1 <= n_components <= n_features:
        target_components = n_components
    else:
        raise ValueError(
            f"pca_recon_components must be between 1 and {n_features}, got {n_components}"
        )

    effective_components = min(target_components, len(fit_X))
    pca = PCA(n_components=effective_components, random_state=random_state)
    pca.fit(fit_X)
    scores = _score_inductive_model("PCA Reconstruction", pca, X_test)
    threshold = float(np.percentile(scores, alert_percentile))
    preds = (scores >= threshold).astype(int)
    metrics = _compute_binary_metrics("PCA Reconstruction", y_test, scores, preds, k=top_k)
    return metrics, scores, pca, threshold


def evaluate_pca_reconstruction(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: pd.Series,
    y_test: pd.Series,
    n_components: int | None = None,
    alert_percentile: float = 99.8,
    random_state: int = 42,
    top_k: int = 100,
    train_normal_only: bool = False,
) -> tuple[dict[str, Any], np.ndarray]:
    """Train and evaluate a PCA reconstruction-error anomaly detector."""
    metrics, scores, _, _ = _fit_pca_reconstruction(
        X_train,
        X_test,
        y_train,
        y_test,
        n_components=n_components,
        alert_percentile=alert_percentile,
        random_state=random_state,
        top_k=top_k,
        train_normal_only=train_normal_only,
    )
    return metrics, scores


def evaluate_autoencoder(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_test: pd.Series,
    epochs: int = 20,
    batch_size: int = 256,
    alert_percentile: float = 99.8,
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
    _validate_alert_percentile(alert_percentile)
    if train_normal_only and y_train is None:
        raise ValueError("y_train is required when train_normal_only=True.")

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
    val_split = 0.1 if len(fit_X) >= 10 else 0.0
    model.fit(
        fit_X,
        fit_X,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=val_split,
        verbose=0,
    )
    reconstructed = model.predict(X_test, verbose=0)
    recon_error = np.mean((X_test - reconstructed) ** 2, axis=1)
    threshold = float(np.percentile(recon_error, alert_percentile))
    preds = (recon_error >= threshold).astype(int)
    metrics = _compute_binary_metrics("Autoencoder", y_test, recon_error, preds, k=top_k)
    return metrics, recon_error


def score_from_bundle(
    model_bundle_path: Path,
    data_csv: Path,
    output_csv: Path,
) -> pd.DataFrame:
    """Score transactions CSV using a saved best_model.joblib anomaly bundle."""
    if not model_bundle_path.is_file():
        raise FileNotFoundError(f"Model bundle not found: {model_bundle_path}")
    if not data_csv.is_file():
        raise FileNotFoundError(f"Transactions CSV not found: {data_csv}")

    bundle = joblib.load(model_bundle_path)
    required_keys = {"model_name", "model", "preprocessor", "feature_columns", "threshold"}
    if not required_keys.issubset(bundle):
        raise ValueError(f"Model bundle missing required keys: {sorted(required_keys)}")

    df = pd.read_csv(data_csv)
    if df.empty:
        raise ValueError(f"Transactions CSV '{data_csv}' is empty.")

    feature_columns: list[str] = list(bundle["feature_columns"])
    missing_cols = [col for col in feature_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Transactions CSV missing required feature columns: {missing_cols}")

    X_scaled = bundle["preprocessor"].transform(df[feature_columns])
    scores = _score_inductive_model(str(bundle["model_name"]), bundle["model"], X_scaled)
    threshold = float(bundle["threshold"])

    scored = df.copy()
    scored["AnomalyScore"] = scores
    scored["IsAlert"] = (scores >= threshold).astype(int)
    scored = scored.sort_values("AnomalyScore", ascending=False).reset_index(drop=True)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    scored.to_csv(output_csv, index=False)
    LOGGER.info(
        "Scored %d transactions with %s (%d alerts) -> %s",
        len(scored),
        bundle["model_name"],
        int(scored["IsAlert"].sum()),
        output_csv,
    )
    return scored


def run_pipeline(
    data_csv: Path = DEFAULT_DATA_CSV,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    test_size: float = 0.25,
    random_state: int = 42,
    pca_sample_size: int = 10000,
    tsne_sample_size: int = 2000,
    ocsvm_train_size: int = 20000,
    ocsvm_test_size: int = 10000,
    pca_recon_components: int | None = None,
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
    _validate_alert_percentile(alert_percentile)
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}")
    output_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(data_csv)
    feature_columns = [c for c in df.columns if c != TARGET_COL]

    X_train, X_test, y_train, y_test, preprocessor = split_and_scale(
        df, test_size=test_size, random_state=random_state
    )

    if not skip_projections and not skip_plots:
        proj_cols = [c for c in feature_columns if c != "Time"]
        if proj_cols:
            proj_scaled = _build_numeric_preprocessor().fit_transform(df[proj_cols])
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
    inductive_artifacts: dict[str, tuple[Any, float]] = {}

    iso_metrics, iso_scores, iso_model, iso_threshold = _fit_isolation_forest(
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
    inductive_artifacts["Isolation Forest"] = (iso_model, iso_threshold)

    lof_metrics, lof_scores = evaluate_lof(X_test, y_train, y_test, top_k=top_k)
    results.append(lof_metrics)
    curve_data["Local Outlier Factor"] = (np.asarray(y_test), lof_scores)

    ocsvm_metrics, ocsvm_scores, ocsvm_y_test, ocsvm_model, ocsvm_threshold = _fit_ocsvm(
        X_train,
        X_test,
        y_train,
        y_test,
        train_subset_size=ocsvm_train_size,
        test_subset_size=ocsvm_test_size,
        alert_percentile=alert_percentile,
        random_state=random_state,
        top_k=top_k,
        train_normal_only=train_normal_only,
    )
    results.append(ocsvm_metrics)
    curve_data["One-Class SVM"] = (np.asarray(ocsvm_y_test), ocsvm_scores)
    inductive_artifacts["One-Class SVM"] = (ocsvm_model, ocsvm_threshold)

    pca_metrics, pca_scores, pca_model, pca_threshold = _fit_pca_reconstruction(
        X_train,
        X_test,
        y_train,
        y_test,
        n_components=pca_recon_components,
        alert_percentile=alert_percentile,
        random_state=random_state,
        top_k=top_k,
        train_normal_only=train_normal_only,
    )
    results.append(pca_metrics)
    curve_data["PCA Reconstruction"] = (np.asarray(y_test), pca_scores)
    inductive_artifacts["PCA Reconstruction"] = (pca_model, pca_threshold)

    if include_autoencoder:
        ae_metrics, ae_scores = evaluate_autoencoder(
            X_train,
            X_test,
            y_test,
            epochs=autoencoder_epochs,
            alert_percentile=alert_percentile,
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
    inductive_df = comparison_df[comparison_df["Model"].isin(INDUCTIVE_MODELS)]
    best_inductive_model = str(inductive_df.iloc[0]["Model"])
    fitted_model, fitted_threshold = inductive_artifacts[best_inductive_model]
    bundle_path = output_dir / "best_model.joblib"
    joblib.dump(
        {
            "model_name": best_inductive_model,
            "model": fitted_model,
            "preprocessor": preprocessor,
            "feature_columns": feature_columns,
            "threshold": fitted_threshold,
            "alert_percentile": alert_percentile,
        },
        bundle_path,
    )

    metadata = {
        "rows_total": len(df),
        "feature_count": len(feature_columns),
        "fraud_rate": float(df[TARGET_COL].mean()),
        "test_size": test_size,
        "random_state": random_state,
        "train_normal_only": train_normal_only,
        "alert_percentile": alert_percentile,
        "top_k": top_k,
        "models_evaluated": comparison_df["Model"].tolist(),
        "best_model_by_ap": best_model,
        "best_inductive_model": best_inductive_model,
        "best_model_threshold": fitted_threshold,
    }
    metadata_path = output_dir / "run_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    LOGGER.info("Saved model comparison to %s\n%s", comparison_path, comparison_df.to_string(index=False))
    LOGGER.info("Saved best inductive model (%s) bundle to %s", best_inductive_model, bundle_path)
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
    parser.add_argument("--pca-recon-components", type=int, default=None, help="Component count for PCA reconstruction detector (default: half of features)")
    parser.add_argument("--alert-percentile", type=float, default=99.8, help="Score percentile threshold for anomaly alerts")
    parser.add_argument("--top-k", type=int, default=100, help="K value for Precision@K")
    parser.add_argument("--train-normal-only", action="store_true", help="Fit inductive detectors on Class==0 rows only")
    parser.add_argument("--include-autoencoder", action="store_true", help="Also train the optional Keras Autoencoder (requires TensorFlow)")
    parser.add_argument("--autoencoder-epochs", type=int, default=20, help="Epochs for the optional Keras Autoencoder")
    parser.add_argument("--score-only", action="store_true", help="Score a transactions CSV using a saved best_model.joblib bundle")
    parser.add_argument("--model-bundle", type=Path, default=DEFAULT_OUTPUT_DIR / "best_model.joblib", help="Saved model bundle path for --score-only")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_DIR / "scored_transactions.csv", help="Output CSV path for --score-only")
    parser.add_argument("--skip-projections", action="store_true", help="Skip generating PCA and t-SNE charts")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating all PNG charts")
    parser.add_argument("--show", action="store_true", help="Display plot windows interactively")
    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    args = build_parser().parse_args(argv)
    if args.score_only:
        score_from_bundle(
            model_bundle_path=args.model_bundle,
            data_csv=args.data_csv,
            output_csv=args.output_csv,
        )
        return
    run_pipeline(
        data_csv=args.data_csv,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        pca_sample_size=args.pca_sample_size,
        tsne_sample_size=args.tsne_sample_size,
        ocsvm_train_size=args.ocsvm_train_size,
        ocsvm_test_size=args.ocsvm_test_size,
        pca_recon_components=args.pca_recon_components,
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
