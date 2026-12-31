"""Offline unit and smoke tests for frauddetection.py."""

from __future__ import annotations

import builtins
import json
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


def test_load_dataset_validates_file_columns_and_binary_target(tmp_path: Path) -> None:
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

    bad_target_csv = tmp_path / "bad_target.csv"
    pd.DataFrame({"V1": [1.0, 2.0], "Class": [0, 2]}).to_csv(bad_target_csv, index=False)
    with pytest.raises(ValueError, match="binary target"):
        fd.load_dataset(bad_target_csv)

    nan_target_csv = tmp_path / "nan_target.csv"
    pd.DataFrame({"V1": [1.0, 2.0], "Class": [0.0, np.nan]}).to_csv(nan_target_csv, index=False)
    with pytest.raises(ValueError, match="missing values"):
        fd.load_dataset(nan_target_csv)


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


def test_split_and_scale_imputes_nans_and_fits_train_only() -> None:
    df = _make_synthetic_transactions()
    df.loc[0, "Amount"] = np.nan
    df.loc[5, "V1"] = np.nan
    X_train, X_test, y_train, y_test, preprocessor = fd.split_and_scale(
        df, test_size=0.25, random_state=42
    )

    assert X_train.shape[0] == 150
    assert X_test.shape[0] == 50
    assert len(y_train) == 150
    assert len(y_test) == 50
    assert not np.isnan(X_train).any()
    assert not np.isnan(X_test).any()
    assert np.allclose(X_train.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(X_train.std(axis=0), 1.0, atol=1e-7)
    scaler = preprocessor.named_steps["standardscaler"]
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

    with pytest.raises(ValueError, match="sample_size"):
        fd.run_pca_projection(X_scaled, y, pca_path, sample_size=0, no_show=True)


def test_validation_guards_on_evaluators() -> None:
    X = np.zeros((10, 4))
    y = pd.Series([0] * 9 + [1])
    with pytest.raises(ValueError, match="alert_percentile"):
        fd.evaluate_isolation_forest(X, X, y, y, alert_percentile=100.0)
    with pytest.raises(ValueError, match="n_neighbors"):
        fd.evaluate_lof(X, y, y, n_neighbors=0)
    with pytest.raises(ValueError, match="train_subset_size"):
        fd.evaluate_ocsvm(X, X, y, y, train_subset_size=0)
    with pytest.raises(ValueError, match="pca_recon_components"):
        fd.evaluate_pca_reconstruction(X, X, y, y, n_components=5)
    with pytest.raises(ValueError, match="epochs"):
        fd.evaluate_autoencoder(X, X, y, epochs=0)
    with pytest.raises(ValueError, match="y_train is required"):
        fd.evaluate_autoencoder(X, X, y, train_normal_only=True, y_train=None)


def test_ocsvm_random_subsampling_is_reproducible_on_ordered_inputs() -> None:
    df = _make_synthetic_transactions(n_normal=120, n_fraud=20).sort_values("Class")
    X = df.drop(columns=["Time", "Class"]).to_numpy()
    y = df["Class"].reset_index(drop=True)

    m1, s1, y1 = fd.evaluate_ocsvm(
        X, X, y, y, train_subset_size=50, test_subset_size=40, alert_percentile=85.0, random_state=7, top_k=10
    )
    m2, s2, y2 = fd.evaluate_ocsvm(
        X, X, y, y, train_subset_size=50, test_subset_size=40, alert_percentile=85.0, random_state=7, top_k=10
    )

    assert np.allclose(s1, s2)
    assert y1.index.equals(y2.index)
    assert set(y1.unique()) == {0, 1}
    assert m1["Alerts"] > 0
    assert m1["Precision"] == pytest.approx(m2["Precision"])


def test_evaluate_pca_reconstruction_separates_anomalies() -> None:
    df = _make_synthetic_transactions(n_normal=180, n_fraud=20)
    X_train, X_test, y_train, y_test, _ = fd.split_and_scale(df, test_size=0.25, random_state=42)
    metrics, scores = fd.evaluate_pca_reconstruction(
        X_train, X_test, y_train, y_test, n_components=3, alert_percentile=90.0, top_k=10, train_normal_only=True
    )

    assert len(scores) == len(y_test)
    assert metrics["Model"] == "PCA Reconstruction"
    assert metrics["ROC_AUC"] > 0.85
    assert metrics["Alerts"] > 0


def test_evaluate_autoencoder_reports_missing_tensorflow(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "tensorflow" or name.startswith("tensorflow."):
            raise ImportError("No module named 'tensorflow'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(ImportError, match="requirements-optional.txt"):
        fd.evaluate_autoencoder(np.zeros((10, 4)), np.zeros((5, 4)), pd.Series([0, 0, 1, 0, 0]))


def test_run_pipeline_end_to_end_aligns_precision_at_k_and_bundle_scoring(tmp_path: Path) -> None:
    df = _make_synthetic_transactions()
    df.loc[2, "V2"] = np.nan  # confirm end-to-end NaN tolerance
    csv_path = tmp_path / "creditcard.csv"
    output_dir = tmp_path / "outputs"
    df.to_csv(csv_path, index=False)

    # Deliberately set ocsvm_test_size < top_k to test aligned Precision_at_K column.
    comparison = fd.run_pipeline(
        data_csv=csv_path,
        output_dir=output_dir,
        test_size=0.25,
        random_state=42,
        pca_sample_size=100,
        tsne_sample_size=50,
        ocsvm_train_size=100,
        ocsvm_test_size=30,
        alert_percentile=90.0,
        top_k=40,
        train_normal_only=True,
        no_show=True,
    )

    assert set(comparison["Model"]) == {
        "Isolation Forest",
        "Local Outlier Factor",
        "One-Class SVM",
        "PCA Reconstruction",
    }
    for col in ("Precision_at_K", "K_Used", "Precision", "Recall", "F1", "Alerts"):
        assert col in comparison.columns
    assert not comparison["Precision_at_K"].isna().any()
    assert not comparison["F1"].isna().any()
    assert int(comparison.loc[comparison["Model"] == "One-Class SVM", "K_Used"].iloc[0]) == 30
    assert (comparison["ROC_AUC"] >= 0.0).all()
    assert (comparison["ROC_AUC"] <= 1.0).all()
    assert comparison.loc[comparison["Model"] == "Isolation Forest", "ROC_AUC"].iloc[0] > 0.85

    for filename in (
        "pca_2d.png",
        "tsne_2d.png",
        "roc_pr_curves.png",
        "model_comparison.csv",
        "best_model.joblib",
        "run_metadata.json",
    ):
        path = output_dir / filename
        assert path.is_file(), f"Missing {filename}"
        assert path.stat().st_size > 0

    metadata = json.loads((output_dir / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["train_normal_only"] is True
    assert metadata["best_model_by_ap"] == comparison.iloc[0]["Model"]
    assert metadata["best_inductive_model"] in fd.INDUCTIVE_MODELS

    unlabeled_csv = tmp_path / "new_transactions.csv"
    df.drop(columns=["Class"]).head(25).to_csv(unlabeled_csv, index=False)
    scored_csv = tmp_path / "scored.csv"
    scored = fd.score_from_bundle(output_dir / "best_model.joblib", unlabeled_csv, scored_csv)
    assert scored_csv.is_file()
    assert len(scored) == 25
    assert {"AnomalyScore", "IsAlert"}.issubset(scored.columns)
    assert scored["AnomalyScore"].is_monotonic_decreasing
    assert set(scored["IsAlert"].unique()).issubset({0, 1})


def test_run_pipeline_skip_plots(tmp_path: Path) -> None:
    df = _make_synthetic_transactions(n_normal=60, n_fraud=10)
    csv_path = tmp_path / "creditcard.csv"
    output_dir = tmp_path / "outputs_no_plots"
    df.to_csv(csv_path, index=False)

    fd.run_pipeline(
        data_csv=csv_path,
        output_dir=output_dir,
        ocsvm_train_size=40,
        ocsvm_test_size=20,
        top_k=5,
        skip_plots=True,
    )
    assert (output_dir / "model_comparison.csv").is_file()
    assert (output_dir / "best_model.joblib").is_file()
    assert (output_dir / "run_metadata.json").is_file()
    assert not (output_dir / "roc_pr_curves.png").exists()
    assert not (output_dir / "pca_2d.png").exists()

    with pytest.raises(ValueError, match="top_k"):
        fd.run_pipeline(data_csv=csv_path, output_dir=output_dir, top_k=0, skip_plots=True)
