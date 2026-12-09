"""Scientific evaluation metrics including Approximate Median Significance (AMS)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

DEFAULT_BR: float = 10.0


def compute_ams(s: float, b: float, br: float = DEFAULT_BR) -> float:
    """Compute the ATLAS Higgs Challenge Approximate Median Significance (AMS).

    Formula from CERN Open Data Record 328:
        AMS = sqrt(2 * ((s + b + br) * ln(1 + s / (b + br)) - s))

    Parameters
    ----------
    s:
        Weighted true-positive signal yield (non-negative).
    b:
        Weighted false-positive background yield (non-negative).
    br:
        Constant background regularization term (default 10.0 per official metric).
    """
    if s < 0 or b < 0:
        raise ValueError(f"Signal (s={s}) and background (b={b}) yields must be non-negative.")
    if br <= 0:
        raise ValueError(f"Regularization br={br} must be strictly positive.")
    if s == 0.0:
        return 0.0
    radicand = 2.0 * ((s + b + br) * np.log1p(s / (b + br)) - s)
    return float(np.sqrt(max(0.0, radicand)))


def compute_signal_background_yields(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
    weight_scale: float = 1.0,
) -> tuple[float, float]:
    """Compute weighted true positive signal (s) and false positive background (b) yields."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    w = np.asarray(weights, dtype=float) * float(weight_scale)

    if not (len(y_t) == len(y_p) == len(w)):
        raise ValueError("y_true, y_pred, and weights must have identical lengths.")
    if np.any(w < 0):
        raise ValueError("Event weights must be non-negative.")

    pred_sig = y_p == 1
    s = float(w[(y_t == 1) & pred_sig].sum())
    b = float(w[(y_t == 0) & pred_sig].sum())
    return s, b


def compute_ams_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weights: np.ndarray,
    weight_scale: float = 1.0,
    br: float = DEFAULT_BR,
) -> float:
    """Compute AMS directly from binary labels, binary predictions, and event weights."""
    s, b = compute_signal_background_yields(y_true, y_pred, weights, weight_scale=weight_scale)
    return compute_ams(s, b, br=br)


def sweep_ams_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: np.ndarray,
    weight_scale: float = 1.0,
    thresholds: np.ndarray | None = None,
    br: float = DEFAULT_BR,
) -> pd.DataFrame:
    """Evaluate AMS and classification metrics across probability thresholds."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.99, 95)

    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    w = np.asarray(weights, dtype=float)

    rows: list[dict[str, float]] = []
    for thr in thresholds:
        y_pred = (probs >= thr).astype(int)
        s, b = compute_signal_background_yields(y_t, y_pred, w, weight_scale=weight_scale)
        ams = compute_ams(s, b, br=br)
        rows.append(
            {
                "threshold": float(thr),
                "s": s,
                "b": b,
                "ams": ams,
                "weighted_precision": float(
                    precision_score(y_t, y_pred, sample_weight=w, zero_division=0)
                ),
                "weighted_recall": float(
                    recall_score(y_t, y_pred, sample_weight=w, zero_division=0)
                ),
                "weighted_f1": float(
                    f1_score(y_t, y_pred, sample_weight=w, zero_division=0)
                ),
            }
        )
    return pd.DataFrame(rows)


def evaluate_classifier(
    model_name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    weights: np.ndarray,
    threshold: float = 0.5,
    weight_scale: float = 1.0,
    br: float = DEFAULT_BR,
) -> dict[str, Any]:
    """Compute comprehensive unweighted, physics-weighted, and AMS evaluation metrics."""
    y_t = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_prob, dtype=float)
    w = np.asarray(weights, dtype=float)
    y_pred = (probs >= threshold).astype(int)

    s, b = compute_signal_background_yields(y_t, y_pred, w, weight_scale=weight_scale)
    ams = compute_ams(s, b, br=br)

    cm_unweighted = confusion_matrix(y_t, y_pred)
    report_str = classification_report(
        y_t,
        y_pred,
        target_names=["Background (b)", "Signal (s)"],
        digits=4,
        zero_division=0,
    )
    report_weighted_str = classification_report(
        y_t,
        y_pred,
        sample_weight=w,
        target_names=["Background (b)", "Signal (s)"],
        digits=4,
        zero_division=0,
    )

    return {
        "model": model_name,
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_t, y_pred)),
        "precision": float(precision_score(y_t, y_pred, zero_division=0)),
        "recall": float(recall_score(y_t, y_pred, zero_division=0)),
        "f1": float(f1_score(y_t, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_t, probs)),
        "pr_auc": float(average_precision_score(y_t, probs)),
        "weighted_accuracy": float(accuracy_score(y_t, y_pred, sample_weight=w)),
        "weighted_precision": float(precision_score(y_t, y_pred, sample_weight=w, zero_division=0)),
        "weighted_recall": float(recall_score(y_t, y_pred, sample_weight=w, zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_pred, sample_weight=w, zero_division=0)),
        "weighted_roc_auc": float(roc_auc_score(y_t, probs, sample_weight=w)),
        "weighted_pr_auc": float(average_precision_score(y_t, probs, sample_weight=w)),
        "signal_yield_s": s,
        "background_yield_b": b,
        "ams": ams,
        "confusion_matrix": cm_unweighted,
        "classification_report": report_str,
        "weighted_classification_report": report_weighted_str,
    }
