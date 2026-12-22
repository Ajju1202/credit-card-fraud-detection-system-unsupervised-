"""Offline unit and smoke tests for frauddetection.py."""

from __future__ import annotations

import builtins
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import frauddetection as fd


def _make_synthetic_transactions(n_normal: int = 180, n_fraud: int = 20) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    normal = rng.normal(loc=0.0, scale=1.0, size=(n_normal, 6))
    fraud = rng.normal(loc=4.5, scale=0.8, size=(n_fraud, 6))
    features = np.vstack([normal, fraud])
    labels = np.array([0] * n_normal + [1] * n_fraud)

    df = pd.DataFrame(features, columns=[f"V{i}" for i in range(1, 7)])
    df.insert(0, "Time", np.arange(len(df), dtype=float))
    df["Amount"] = rng.uniform(1.0, 500.0, size=len(df))
    df["Class"] = labels
    return df.sample(frac=1.0, random_state=42).reset_index(drop=True)


def test_load_dataset_validates_file_and_columns(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="creditcard.csv"):
        fd.load_dataset(tmp_path / "missing.csv")

    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"V1": [1.0, 2.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Class"):
        fd.load_dataset(bad_csv)

    empty_csv = tmp_path / "empty.csv"
    pd.DataFrame(columns=["V1", "Class"]).to_csv(empty_csv, index=False)
    with pytest.raises(ValueError, match="empty"):
        fd.load_dataset(empty_csv)


def test_compute_contamination_handles_edge_cases() -> None:
    assert fd.compute_contamination(pd.Series([0, 0, 0, 1])) == pytest.approx(0.25)
    assert fd.compute_contamination(pd.Series([1, 1, 1, 0])) == pytest.approx(0.5)
    assert fd.compute_contamination(pd.Series([0, 0, 0, 0]), default=0.005) == pytest.approx(0.005)


def test_compute_precision_at_k_behavior_and_validation() -> None:
    y_true = np.array([0, 1, 0, 1, 1])
    scores = np.array([0.1, 0.9, 0.2, 0.8, 0.4])
    assert fd.compute_precision_at_k(y_true, scores, k=2) == pytest.approx(1.0)
    assert fd.compute_precision_at_k(y_true, scores, k=100) == pytest.approx(0.6)

    with pytest.raises(ValueError, match="positive"):
        fd.compute_precision_at_k(y_true, scores, k=0)
    with pytest.raises(ValueError, match="empty"):
        fd.compute_precision_at_k(np.array([]), np.array([]), k=5)


def test_split_and_scale_fits_only_on_train_split() -> None:
    df = _make_synthetic_transactions()
    X_train, X_test, y_train, y_test, scaler = fd.split_and_scale(df, test_size=0.25, random_state=42)

    assert X_train.shape[0] == 150
    assert X_test.shape[0] == 50
    assert len(y_train) == 150
    assert len(y_test) == 50
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-7)
    assert not np.allclose(scaler.mean_, df.drop(columns=["Class"]).mean().to_numpy())


def test_pca_and_tsne_projections_save_plots(tmp_path: Path) -> None:
    df = _make_synthetic_transactions(n_normal=40, n_fraud=10)
    X_scaled = df.drop(columns=["Time", "Class"]).to_numpy()
    y = df["Class"].to_numpy()

    pca_path = tmp_path / "pca_2d.png"
    tsne_path = tmp_path / "tsne_2d.png"

    pca_coords = fd.run_pca_projection(X_scaled, y, pca_path, sample_size=40, no_show=True)
    tsne_coords = fd.run_tsne_projection(X_scaled, y, tsne_path, sample_size=30, no_show=True)

    assert pca_coords.shape == (40, 2)
    assert tsne_coords.shape == (30, 2)
    assert pca_path.is_file() and pca_path.stat().st_size > 0
    assert tsne_path.is_file() and tsne_path.stat().st_size > 0


def test_evaluate_autoencoder_reports_missing_tensorflow(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tensorflow" or name.startswith("tensorflow."):
            raise ImportError("No module named 'tensorflow'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="requirements-optional.txt"):
        fd.evaluate_autoencoder(np.zeros((10, 4)), np.zeros((5, 4)), pd.Series([0, 0, 1, 0, 0]))


def test_run_pipeline_end_to_end(tmp_path: Path) -> None:
    df = _make_synthetic_transactions()
    csv_path = tmp_path / "creditcard.csv"
    output_dir = tmp_path / "outputs"
    df.to_csv(csv_path, index=False)

    comparison = fd.run_pipeline(
        data_csv=csv_path,
        output_dir=output_dir,
        test_size=0.25,
        random_state=42,
        pca_sample_size=100,
        tsne_sample_size=50,
        ocsvm_train_size=100,
        ocsvm_test_size=50,
        alert_percentile=90.0,
        top_k=10,
        no_show=True,
    )

    assert set(comparison["Model"]) == {"Isolation Forest", "Local Outlier Factor", "One-Class SVM"}
    assert (comparison["ROC_AUC"] >= 0.0).all()
    assert (comparison["ROC_AUC"] <= 1.0).all()
    assert comparison.loc[comparison["Model"] == "Isolation Forest", "ROC_AUC"].iloc[0] > 0.85

    for filename in ("pca_2d.png", "tsne_2d.png", "model_comparison.csv"):
        path = output_dir / filename
        assert path.is_file(), f"Missing {filename}"
        assert path.stat().st_size > 0
