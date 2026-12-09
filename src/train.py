"""Reproducible training, hyperparameter tuning, and model persistence pipeline."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src import METRICS_DIR, MODELS_DIR, PROJECT_ROOT
from src.data_loader import PHYSICS_FEATURES, load_raw_dataset
from src.evaluate import evaluate_classifier, sweep_ams_thresholds
from src.feature_engineering import engineer_physics_features
from src.preprocessing import (
    AtlasPhysicsPreprocessor,
    SplitData,
    compute_balanced_physics_weights,
    create_stratified_splits,
)

RANDOM_SEED: int = 42


@dataclass
class TrainedModelRecord:
    """Metadata and timings recorded for each trained model."""

    model_name: str
    best_params: dict[str, Any]
    train_time_sec: float
    inference_time_sec: float
    inference_ms_per_1k_events: float
    val_roc_auc_weighted: float
    val_best_threshold: float
    val_best_ams: float
    artifact_path: str


def prepare_feature_matrices(
    splits: SplitData,
    use_engineered_features: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Apply strictly row-wise feature engineering to train/val/test feature frames."""
    if not use_engineered_features:
        return splits.X_train.copy(), splits.X_val.copy(), splits.X_test.copy()
    return (
        engineer_physics_features(splits.X_train),
        engineer_physics_features(splits.X_val),
        engineer_physics_features(splits.X_test),
    )


def tune_logistic_regression(
    X_train_scaled: pd.DataFrame,
    y_train: np.ndarray,
    w_train_bal: np.ndarray,
    X_val_scaled: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    val_weight_scale: float,
    c_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
) -> tuple[LogisticRegression, dict[str, Any], float, float, float, float]:
    """Tune L2 Logistic Regression regularization strength C on validation AMS/AUC."""
    best_model: LogisticRegression | None = None
    best_params: dict[str, Any] = {}
    best_ams = -1.0
    best_thr = 0.5
    best_auc = 0.0
    best_train_time = 0.0

    for c_val in c_grid:
        clf = LogisticRegression(
            C=c_val,
            max_iter=1000,
            solver="lbfgs",
            random_state=RANDOM_SEED,
        )
        t0 = time.perf_counter()
        clf.fit(X_train_scaled, y_train, sample_weight=w_train_bal)
        train_time = time.perf_counter() - t0

        val_probs = clf.predict_proba(X_val_scaled)[:, 1]
        sweep = sweep_ams_thresholds(
            y_val, val_probs, w_val, weight_scale=val_weight_scale
        )
        peak_row = sweep.loc[sweep["ams"].idxmax()]
        val_metrics = evaluate_classifier(
            "Logistic Regression",
            y_val,
            val_probs,
            w_val,
            threshold=float(peak_row["threshold"]),
            weight_scale=val_weight_scale,
        )
        if float(peak_row["ams"]) > best_ams:
            best_ams = float(peak_row["ams"])
            best_thr = float(peak_row["threshold"])
            best_auc = float(val_metrics["weighted_roc_auc"])
            best_model = clf
            best_params = {"C": c_val, "max_iter": 1000, "solver": "lbfgs", "scaled": True}
            best_train_time = train_time

    assert best_model is not None
    return best_model, best_params, best_train_time, best_auc, best_thr, best_ams


def tune_random_forest(
    X_train_tree: pd.DataFrame,
    y_train: np.ndarray,
    w_train_bal: np.ndarray,
    X_val_tree: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    val_weight_scale: float,
    param_grid: list[dict[str, Any]] | None = None,
) -> tuple[RandomForestClassifier, dict[str, Any], float, float, float, float]:
    """Tune Random Forest depth/leaf hyperparameters on validation set, then refit winner."""
    if param_grid is None:
        param_grid = [
            {"n_estimators": 150, "max_depth": 12, "min_samples_leaf": 20, "max_features": "sqrt"},
            {"n_estimators": 150, "max_depth": 16, "min_samples_leaf": 10, "max_features": "sqrt"},
            {"n_estimators": 150, "max_depth": 20, "min_samples_leaf": 5, "max_features": "sqrt"},
        ]

    best_model: RandomForestClassifier | None = None
    best_params: dict[str, Any] = {}
    best_ams = -1.0
    best_thr = 0.5
    best_auc = 0.0
    best_train_time = 0.0

    for params in param_grid:
        clf = RandomForestClassifier(
            **params,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        t0 = time.perf_counter()
        clf.fit(X_train_tree, y_train, sample_weight=w_train_bal)
        train_time = time.perf_counter() - t0

        val_probs = clf.predict_proba(X_val_tree)[:, 1]
        sweep = sweep_ams_thresholds(
            y_val, val_probs, w_val, weight_scale=val_weight_scale
        )
        peak_row = sweep.loc[sweep["ams"].idxmax()]
        val_metrics = evaluate_classifier(
            "Random Forest",
            y_val,
            val_probs,
            w_val,
            threshold=float(peak_row["threshold"]),
            weight_scale=val_weight_scale,
        )
        if float(peak_row["ams"]) > best_ams:
            best_ams = float(peak_row["ams"])
            best_thr = float(peak_row["threshold"])
            best_auc = float(val_metrics["weighted_roc_auc"])
            best_model = clf
            best_params = dict(params)
            best_train_time = train_time

    assert best_model is not None
    return best_model, best_params, best_train_time, best_auc, best_thr, best_ams


def tune_xgboost(
    X_train_tree: pd.DataFrame,
    y_train: np.ndarray,
    w_train_bal: np.ndarray,
    X_val_tree: pd.DataFrame,
    y_val: np.ndarray,
    w_val: np.ndarray,
    w_val_bal: np.ndarray,
    val_weight_scale: float,
    param_grid: list[dict[str, Any]] | None = None,
) -> tuple[XGBClassifier, dict[str, Any], float, float, float, float]:
    """Tune XGBoost Classifier with histogram splitting and early stopping on validation set."""
    if param_grid is None:
        param_grid = [
            {"max_depth": 5, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 2.0},
            {"max_depth": 6, "learning_rate": 0.06, "subsample": 0.85, "colsample_bytree": 0.85, "reg_lambda": 2.0},
            {"max_depth": 8, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0},
        ]

    best_model: XGBClassifier | None = None
    best_params: dict[str, Any] = {}
    best_ams = -1.0
    best_thr = 0.5
    best_auc = 0.0
    best_train_time = 0.0

    for params in param_grid:
        clf = XGBClassifier(
            n_estimators=600,
            **params,
            tree_method="hist",
            eval_metric="logloss",
            early_stopping_rounds=30,
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
        t0 = time.perf_counter()
        clf.fit(
            X_train_tree,
            y_train,
            sample_weight=w_train_bal,
            eval_set=[(X_val_tree, y_val)],
            sample_weight_eval_set=[w_val_bal],
            verbose=False,
        )
        train_time = time.perf_counter() - t0

        val_probs = clf.predict_proba(X_val_tree)[:, 1]
        sweep = sweep_ams_thresholds(
            y_val, val_probs, w_val, weight_scale=val_weight_scale
        )
        peak_row = sweep.loc[sweep["ams"].idxmax()]
        val_metrics = evaluate_classifier(
            "XGBoost",
            y_val,
            val_probs,
            w_val,
            threshold=float(peak_row["threshold"]),
            weight_scale=val_weight_scale,
        )
        if float(peak_row["ams"]) > best_ams:
            best_ams = float(peak_row["ams"])
            best_thr = float(peak_row["threshold"])
            best_auc = float(val_metrics["weighted_roc_auc"])
            best_model = clf
            best_params = {**params, "best_iteration": int(clf.best_iteration)}
            best_train_time = train_time

    assert best_model is not None
    return best_model, best_params, best_train_time, best_auc, best_thr, best_ams


def run_training_pipeline(
    raw_path: Path | None = None,
    models_dir: Path = MODELS_DIR,
    metrics_dir: Path = METRICS_DIR,
    use_engineered_features: bool = True,
    nrows: int | None = None,
) -> dict[str, Any]:
    """Execute end-to-end training, validation tuning, held-out testing, and persistence."""
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    df = load_raw_dataset(raw_path=raw_path, nrows=nrows)
    splits = create_stratified_splits(
        df,
        feature_cols=list(PHYSICS_FEATURES),
        train_frac=0.60,
        val_frac=0.20,
        test_frac=0.20,
        random_state=RANDOM_SEED,
    )

    X_train_eng, X_val_eng, X_test_eng = prepare_feature_matrices(
        splits, use_engineered_features=use_engineered_features
    )

    # Preprocessor 1: Unscaled (for tree models)
    prep_tree = AtlasPhysicsPreprocessor(add_missing_indicators=True, scale_features=False)
    X_train_tree = prep_tree.fit_transform(X_train_eng)
    X_val_tree = prep_tree.transform(X_val_eng)
    X_test_tree = prep_tree.transform(X_test_eng)

    # Preprocessor 2: Standardized (for Logistic Regression)
    prep_scaled = AtlasPhysicsPreprocessor(add_missing_indicators=True, scale_features=True)
    X_train_scaled = prep_scaled.fit_transform(X_train_eng)
    X_val_scaled = prep_scaled.transform(X_val_eng)
    X_test_scaled = prep_scaled.transform(X_test_eng)

    joblib.dump(prep_tree, models_dir / "preprocessor_tree.joblib")
    joblib.dump(prep_scaled, models_dir / "preprocessor_scaled.joblib")

    w_train_bal = compute_balanced_physics_weights(splits.y_train, splits.w_train)
    w_val_bal = compute_balanced_physics_weights(splits.y_val, splits.w_val)

    # 1. Logistic Regression
    lr_model, lr_params, lr_time, lr_val_auc, lr_thr, lr_val_ams = tune_logistic_regression(
        X_train_scaled,
        splits.y_train,
        w_train_bal,
        X_val_scaled,
        splits.y_val,
        splits.w_val,
        splits.val_weight_scale,
    )
    joblib.dump(lr_model, models_dir / "logistic_regression.joblib")

    # 2. Random Forest
    rf_model, rf_params, rf_time, rf_val_auc, rf_thr, rf_val_ams = tune_random_forest(
        X_train_tree,
        splits.y_train,
        w_train_bal,
        X_val_tree,
        splits.y_val,
        splits.w_val,
        splits.val_weight_scale,
    )
    joblib.dump(rf_model, models_dir / "random_forest.joblib")

    # 3. XGBoost
    xgb_model, xgb_params, xgb_time, xgb_val_auc, xgb_thr, xgb_val_ams = tune_xgboost(
        X_train_tree,
        splits.y_train,
        w_train_bal,
        X_val_tree,
        splits.y_val,
        splits.w_val,
        w_val_bal,
        splits.val_weight_scale,
    )
    joblib.dump(xgb_model, models_dir / "xgboost.joblib")

    # Final evaluation on held-out test set (touched strictly once, with validation-selected thresholds)
    model_specs = [
        ("Logistic Regression", lr_model, lr_params, lr_time, lr_val_auc, lr_thr, lr_val_ams, X_test_scaled, X_val_scaled, "logistic_regression.joblib"),
        ("Random Forest", rf_model, rf_params, rf_time, rf_val_auc, rf_thr, rf_val_ams, X_test_tree, X_val_tree, "random_forest.joblib"),
        ("XGBoost", xgb_model, xgb_params, xgb_time, xgb_val_auc, xgb_thr, xgb_val_ams, X_test_tree, X_val_tree, "xgboost.joblib"),
    ]

    records: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []
    sweep_frames: list[pd.DataFrame] = []
    test_probs_map: dict[str, np.ndarray] = {}

    for name, clf, params, tr_time, val_auc, best_thr, val_ams, X_te, X_va, fname in model_specs:
        t0 = time.perf_counter()
        test_probs = clf.predict_proba(X_te)[:, 1]
        inf_time = time.perf_counter() - t0
        inf_ms_1k = 1000.0 * inf_time / (len(X_te) / 1000.0)
        test_probs_map[name] = test_probs

        artifact_path = models_dir / fname
        try:
            rel_artifact_path = artifact_path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
        except ValueError:
            rel_artifact_path = fname

        records.append(
            asdict(
                TrainedModelRecord(
                    model_name=name,
                    best_params=params,
                    train_time_sec=round(tr_time, 4),
                    inference_time_sec=round(inf_time, 4),
                    inference_ms_per_1k_events=round(inf_ms_1k, 4),
                    val_roc_auc_weighted=round(val_auc, 6),
                    val_best_threshold=round(best_thr, 4),
                    val_best_ams=round(val_ams, 4),
                    artifact_path=rel_artifact_path,
                )
            )
        )

        # Validation threshold curve for plotting AMS vs threshold
        val_probs = clf.predict_proba(X_va)[:, 1]
        val_sweep = sweep_ams_thresholds(
            splits.y_val, val_probs, splits.w_val, weight_scale=splits.val_weight_scale
        )
        val_sweep["model"] = name
        sweep_frames.append(val_sweep)

        # Evaluate both at default 0.50 and validation-optimized threshold
        for eval_tag, thr in [("default_0.50", 0.50), ("val_optimal_ams", best_thr)]:
            res = evaluate_classifier(
                name,
                splits.y_test,
                test_probs,
                splits.w_test,
                threshold=thr,
                weight_scale=splits.test_weight_scale,
            )
            res_summary = {
                k: v
                for k, v in res.items()
                if k not in {"confusion_matrix", "classification_report", "weighted_classification_report"}
            }
            res_summary["threshold_policy"] = eval_tag
            res_summary["confusion_matrix"] = res["confusion_matrix"].tolist()
            eval_rows.append(res_summary)

    pd.DataFrame(records).to_csv(metrics_dir / "training_summary.csv", index=False)
    pd.DataFrame(eval_rows).to_csv(metrics_dir / "heldout_evaluation_metrics.csv", index=False)
    pd.concat(sweep_frames, ignore_index=True).to_csv(
        metrics_dir / "validation_ams_threshold_sweep.csv", index=False
    )
    with (metrics_dir / "experiment_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "random_seed": RANDOM_SEED,
                "use_engineered_features": use_engineered_features,
                "n_train": int(len(splits.y_train)),
                "n_val": int(len(splits.y_val)),
                "n_test": int(len(splits.y_test)),
                "n_features_tree": int(X_train_tree.shape[1]),
                "n_features_scaled": int(X_train_scaled.shape[1]),
                "models": records,
                "heldout_results": eval_rows,
            },
            fh,
            indent=2,
        )

    return {
        "splits": splits,
        "X_train_tree": X_train_tree,
        "X_val_tree": X_val_tree,
        "X_test_tree": X_test_tree,
        "X_test_scaled": X_test_scaled,
        "models": {"Logistic Regression": lr_model, "Random Forest": rf_model, "XGBoost": xgb_model},
        "test_probs": test_probs_map,
        "records": records,
        "eval_rows": eval_rows,
    }


def main() -> int:
    """CLI entry point for reproducible model training and held-out evaluation."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Train and evaluate ATLAS Higgs classifiers.")
    parser.add_argument("--nrows", type=int, default=None, help="Optional row limit for quick runs.")
    parser.add_argument(
        "--no-engineered",
        action="store_true",
        help="Train on the 30 baseline ATLAS features without engineered physics features.",
    )
    args = parser.parse_args()

    artifacts = run_training_pipeline(
        use_engineered_features=not args.no_engineered,
        nrows=args.nrows,
    )
    summary_df = pd.DataFrame(artifacts["records"])
    eval_df = pd.DataFrame(artifacts["eval_rows"])
    print("\n=== Training & Validation Summary ===")
    print(summary_df[["model_name", "train_time_sec", "val_roc_auc_weighted", "val_best_threshold", "val_best_ams"]].to_string(index=False))
    print("\n=== Held-Out Evaluation Summary ===")
    print(eval_df[["model", "threshold_policy", "threshold", "accuracy", "roc_auc", "weighted_roc_auc", "ams"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
