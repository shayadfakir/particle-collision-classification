"""Fast smoke tests for the end-to-end training and evaluation pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.data_loader import EXPECTED_COLUMNS, MISSING_SENTINEL, PHYSICS_FEATURES
from src.train import run_training_pipeline


def test_training_pipeline_smoke_on_tmp_csv(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n_rows = 240
    data: dict[str, object] = {"EventId": np.arange(1, n_rows + 1)}
    for col in PHYSICS_FEATURES:
        if col == "PRI_jet_num":
            data[col] = rng.integers(0, 4, size=n_rows)
        elif "phi" in col:
            data[col] = rng.uniform(-np.pi, np.pi, size=n_rows)
        elif "eta" in col:
            data[col] = rng.normal(0.0, 1.5, size=n_rows)
        else:
            data[col] = rng.uniform(15.0, 180.0, size=n_rows)

    df = pd.DataFrame(data)
    df.loc[df["PRI_jet_num"] == 0, "PRI_jet_leading_pt"] = MISSING_SENTINEL
    df.loc[df["PRI_jet_num"] <= 1, "PRI_jet_subleading_pt"] = MISSING_SENTINEL
    df["Weight"] = rng.uniform(0.01, 1.5, size=n_rows)
    df["Label"] = np.where(np.arange(n_rows) % 3 == 0, "s", "b")
    df["KaggleSet"] = "t"
    df["KaggleWeight"] = df["Weight"]
    df = df[list(EXPECTED_COLUMNS)]

    raw_csv = tmp_path / "mini.csv.gz"
    df.to_csv(raw_csv, index=False, compression="gzip")

    models_dir = tmp_path / "models"
    metrics_dir = tmp_path / "metrics"
    result = run_training_pipeline(
        raw_path=raw_csv,
        models_dir=models_dir,
        metrics_dir=metrics_dir,
        use_engineered_features=True,
    )

    assert len(result["records"]) == 3
    assert (models_dir / "logistic_regression.joblib").exists()
    assert (models_dir / "random_forest.joblib").exists()
    assert (models_dir / "xgboost.joblib").exists()
    assert (metrics_dir / "heldout_evaluation_metrics.csv").exists()
    assert (metrics_dir / "experiment_metadata.json").exists()
