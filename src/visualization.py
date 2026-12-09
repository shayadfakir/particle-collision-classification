"""Publication-quality scientific visualization utilities for ATLAS Higgs classification."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import precision_recall_curve, roc_curve

SIGNAL_COLOR = "#D62728"
BACKGROUND_COLOR = "#1F77B4"
MODEL_PALETTE = {
    "Logistic Regression": "#1F77B4",
    "Random Forest": "#2CA02C",
    "XGBoost": "#D62728",
}

FEATURE_UNITS: dict[str, str] = {
    "DER_mass_MMC": "GeV",
    "DER_mass_transverse_met_lep": "GeV",
    "DER_mass_vis": "GeV",
    "DER_pt_h": "GeV",
    "DER_deltaeta_jet_jet": "unitless",
    "DER_mass_jet_jet": "GeV",
    "DER_prodeta_jet_jet": "unitless",
    "DER_deltar_tau_lep": "unitless (ΔR)",
    "DER_pt_tot": "GeV",
    "DER_sum_pt": "GeV",
    "DER_pt_ratio_lep_tau": "unitless",
    "DER_met_phi_centrality": "unitless",
    "DER_lep_eta_centrality": "unitless",
    "PRI_tau_pt": "GeV",
    "PRI_tau_eta": "pseudorapidity η",
    "PRI_tau_phi": "rad",
    "PRI_lep_pt": "GeV",
    "PRI_lep_eta": "pseudorapidity η",
    "PRI_lep_phi": "rad",
    "PRI_met": "GeV",
    "PRI_met_phi": "rad",
    "PRI_met_sumet": "GeV",
    "PRI_jet_num": "count",
    "PRI_jet_leading_pt": "GeV",
    "PRI_jet_leading_eta": "pseudorapidity η",
    "PRI_jet_leading_phi": "rad",
    "PRI_jet_subleading_pt": "GeV",
    "PRI_jet_subleading_eta": "pseudorapidity η",
    "PRI_jet_subleading_phi": "rad",
    "PRI_jet_all_pt": "GeV",
    "ENG_dphi_tau_lep": "rad",
    "ENG_dphi_met_lep": "rad",
    "ENG_dphi_met_tau": "rad",
    "ENG_deta_tau_lep": "unitless",
    "ENG_pt_balance_vis_met": "unitless",
    "ENG_tau_lep_pt_asymmetry": "unitless",
    "ENG_vis_to_mmc_mass_ratio": "unitless",
    "ENG_jet_ht_fraction": "unitless",
    "ENG_met_significance_proxy": "GeV^(1/2)",
    "ENG_log1p_tau_pt": "log1p(GeV)",
    "ENG_log1p_lep_pt": "log1p(GeV)",
    "ENG_log1p_met": "log1p(GeV)",
    "ENG_log1p_sum_pt": "log1p(GeV)",
}


def apply_scientific_style() -> None:
    """Configure consistent publication-quality matplotlib/seaborn defaults."""
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#CCCCCC",
        }
    )


def save_figure(fig: plt.Figure, output_path: Path) -> Path:
    """Save figure safely to disk and close it to prevent memory leaks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def format_feature_axis_label(feature_name: str) -> str:
    """Return a feature label annotated with its physical units where defined."""
    unit = FEATURE_UNITS.get(feature_name)
    if unit and unit != "unitless":
        return f"{feature_name} [{unit}]"
    return feature_name


def plot_class_distribution(
    labels: pd.Series,
    weights: pd.Series,
    output_path: Path,
) -> Path:
    """Plot unweighted event counts vs. luminosity-weighted expected event yields."""
    apply_scientific_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    classes = ["b", "s"]
    class_names = ["Background (b)", "Signal (s: H → τ⁺τ⁻)"]
    colors = [BACKGROUND_COLOR, SIGNAL_COLOR]

    counts = [int((labels == c).sum()) for c in classes]
    weighted_yields = [float(weights[labels == c].sum()) for c in classes]

    bars0 = axes[0].bar(class_names, counts, color=colors, edgecolor="black", alpha=0.88)
    axes[0].set_title("Unweighted Simulated Event Counts")
    axes[0].set_ylabel("Number of Simulated Events")
    for bar, val in zip(bars0, counts):
        pct = 100.0 * val / sum(counts)
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    axes[0].set_ylim(0, max(counts) * 1.18)

    bars1 = axes[1].bar(class_names, weighted_yields, color=colors, edgecolor="black", alpha=0.88)
    axes[1].set_title("Luminosity-Weighted Expected Yields (2012 ATLAS Lumi)")
    axes[1].set_ylabel("Sum of Event Weights (Expected Events)")
    axes[1].set_yscale("log")
    for bar, val in zip(bars1, weighted_yields):
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() * 1.12,
            f"{val:,.1f}",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    axes[1].set_ylim(min(weighted_yields) * 0.5, max(weighted_yields) * 3.5)

    fig.suptitle(
        "ATLAS Higgs Boson ML Challenge: Class Balance vs. Physical Event Yields",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_missingness_rates(
    missing_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot percentage of -999.0 sentinel values across features by signal/background."""
    apply_scientific_style()
    subset = missing_df[missing_df["total_missing_pct"] > 0].sort_values(
        "total_missing_pct", ascending=True
    )
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.45 * len(subset))))
    y = np.arange(len(subset))
    height = 0.38

    ax.barh(
        y - height / 2,
        subset["background_missing_pct"],
        height=height,
        color=BACKGROUND_COLOR,
        label="Background (b)",
        alpha=0.88,
    )
    ax.barh(
        y + height / 2,
        subset["signal_missing_pct"],
        height=height,
        color=SIGNAL_COLOR,
        label="Signal (s)",
        alpha=0.88,
    )
    ax.set_yticks(y)
    ax.set_yticklabels(subset["feature"])
    ax.set_xlabel("Undefined / Sentinel (-999.0) Rate [%]")
    ax.set_title("Structural Missingness (-999.0 Sentinel Rates) by Physics Class")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 105)
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_feature_distributions(
    df: pd.DataFrame,
    features: Sequence[str],
    output_path: Path,
    sentinel: float = -999.0,
    weighted: bool = True,
) -> Path:
    """Plot overlaid signal vs. background density histograms for selected features."""
    apply_scientific_style()
    n_cols = 3
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4.2 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    sig_mask = df["Label"] == "s"
    bg_mask = df["Label"] == "b"

    for idx, feat in enumerate(features):
        ax = axes_flat[idx]
        valid = df[feat] != sentinel
        sig_vals = df.loc[sig_mask & valid, feat]
        bg_vals = df.loc[bg_mask & valid, feat]

        lo = float(np.nanpercentile(np.concatenate([sig_vals, bg_vals]), 1))
        hi = float(np.nanpercentile(np.concatenate([sig_vals, bg_vals]), 99))
        if hi <= lo:
            lo, hi = float(sig_vals.min()), float(sig_vals.max()) + 1e-6

        bins = np.linspace(lo, hi, 45)
        sig_w = df.loc[sig_mask & valid, "Weight"] if weighted else None
        bg_w = df.loc[bg_mask & valid, "Weight"] if weighted else None

        ax.hist(
            bg_vals.clip(lo, hi),
            bins=bins,
            weights=bg_w,
            density=True,
            histtype="stepfilled",
            color=BACKGROUND_COLOR,
            alpha=0.35,
            label="Background (b)",
        )
        ax.hist(
            bg_vals.clip(lo, hi),
            bins=bins,
            weights=bg_w,
            density=True,
            histtype="step",
            color=BACKGROUND_COLOR,
            linewidth=1.6,
        )
        ax.hist(
            sig_vals.clip(lo, hi),
            bins=bins,
            weights=sig_w,
            density=True,
            histtype="step",
            color=SIGNAL_COLOR,
            linewidth=2.0,
            label="Signal (s)",
        )
        ax.set_xlabel(format_feature_axis_label(feat))
        ax.set_ylabel("Normalized Weighted Density" if weighted else "Normalized Density")
        ax.set_title(feat)
        if idx == 0:
            ax.legend(loc="best", fontsize=9)

    for j in range(len(features), len(axes_flat)):
        axes_flat[j].set_visible(False)

    weight_tag = "Luminosity-Weighted" if weighted else "Unweighted"
    fig.suptitle(
        f"ATLAS Physics Feature Distributions ({weight_tag}, Valid Measurements != -999.0, 1st–99th pct)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    output_path: Path,
    title: str = "Spearman Rank Correlation Matrix of ATLAS Physics Features",
) -> Path:
    """Plot a lower-triangular correlation heatmap for physics features."""
    apply_scientific_style()
    fig, ax = plt.subplots(figsize=(15, 12.5))
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(
        corr_matrix,
        mask=mask,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        square=True,
        linewidths=0.3,
        cbar_kws={"shrink": 0.75, "label": "Spearman ρ"},
        ax=ax,
    )
    ax.set_title(title, fontsize=14, pad=14)
    ax.tick_params(axis="x", labelsize=8.5, rotation=90)
    ax.tick_params(axis="y", labelsize=8.5)
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_roc_and_pr_curves(
    y_true: np.ndarray,
    model_probs: Mapping[str, np.ndarray],
    sample_weight: np.ndarray | None,
    roc_output_path: Path,
    pr_output_path: Path,
) -> tuple[Path, Path]:
    """Plot weighted ROC and Precision-Recall curves comparing trained models."""
    apply_scientific_style()

    fig_roc, ax_roc = plt.subplots(figsize=(7.5, 6.0))
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_true, probs, sample_weight=sample_weight)
        auc_val = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
        color = MODEL_PALETTE.get(name)
        ax_roc.plot(fpr, tpr, label=f"{name} (Weighted ROC-AUC = {auc_val:.4f})", color=color, linewidth=2.0)
    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Random Baseline (AUC = 0.5000)")
    ax_roc.set_xlabel("False Positive Rate (Weighted Background Efficiency)")
    ax_roc.set_ylabel("True Positive Rate (Weighted Signal Efficiency)")
    ax_roc.set_title("Weighted ROC Curves on Held-Out Evaluation Set")
    ax_roc.legend(loc="lower right")
    roc_saved = save_figure(fig_roc, roc_output_path)

    fig_pr, ax_pr = plt.subplots(figsize=(7.5, 6.0))
    for name, probs in model_probs.items():
        precision, recall, _ = precision_recall_curve(y_true, probs, sample_weight=sample_weight)
        color = MODEL_PALETTE.get(name)
        ax_pr.plot(recall, precision, label=name, color=color, linewidth=2.0)
    ax_pr.set_xlabel("Recall (Weighted Signal Efficiency)")
    ax_pr.set_ylabel("Precision (Weighted Signal Purity)")
    ax_pr.set_title("Weighted Precision-Recall Curves on Held-Out Evaluation Set")
    ax_pr.legend(loc="upper right")
    pr_saved = save_figure(fig_pr, pr_output_path)

    return roc_saved, pr_saved


def plot_confusion_matrices(
    confusion_matrices: Mapping[str, np.ndarray],
    output_path: Path,
    title: str = "Normalized Confusion Matrices (Optimal AMS Thresholds)",
) -> Path:
    """Plot side-by-side confusion matrices (counts and row-normalized proportions)."""
    apply_scientific_style()
    n_models = len(confusion_matrices)
    fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 4.6))
    axes_list = np.atleast_1d(axes).ravel()

    class_labels = ["Background (0)", "Signal (1)"]
    for ax, (name, cm) in zip(axes_list, confusion_matrices.items()):
        row_sums = cm.sum(axis=1, keepdims=True)
        cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums > 0)
        annot = np.array(
            [
                [f"{cm[i, j]:,}\n({100.0 * cm_norm[i, j]:.1f}%)" for j in range(2)]
                for i in range(2)
            ]
        )
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            vmin=0.0,
            vmax=1.0,
            cbar=False,
            xticklabels=class_labels,
            yticklabels=class_labels,
            ax=ax,
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")
        ax.set_title(name)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.03)
    fig.tight_layout()
    return save_figure(fig, output_path)


def plot_ams_threshold_curves(
    threshold_df: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot Approximate Median Significance (AMS) as a function of classification threshold."""
    apply_scientific_style()
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for model_name, grp in threshold_df.groupby("model"):
        color = MODEL_PALETTE.get(str(model_name))
        ax.plot(grp["threshold"], grp["ams"], label=str(model_name), color=color, linewidth=2.0)
        best_row = grp.loc[grp["ams"].idxmax()]
        ax.scatter(
            [best_row["threshold"]],
            [best_row["ams"]],
            color=color,
            edgecolor="black",
            zorder=5,
            s=55,
        )
        ax.annotate(
            f"Peak {best_row['ams']:.3f} @ {best_row['threshold']:.2f}",
            xy=(best_row["threshold"], best_row["ams"]),
            xytext=(8, -10),
            textcoords="offset points",
            fontsize=8.5,
        )
    ax.set_xlabel("Signal Probability Threshold τ")
    ax.set_ylabel("Approximate Median Significance (AMS)")
    ax.set_title("AMS Sensitivity to Classification Probability Threshold")
    ax.legend(loc="lower left")
    fig.tight_layout()
    return save_figure(fig, output_path)
