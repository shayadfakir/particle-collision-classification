"""Domain-informed physics feature engineering for ATLAS H -> tau tau classification."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import MISSING_SENTINEL

ENGINEERED_FEATURE_DESCRIPTIONS: dict[str, str] = {
    "ENG_dphi_tau_lep": "Wrapped azimuthal separation |Delta phi| in [0, pi] between tau and lepton [rad]",
    "ENG_dphi_met_lep": "Wrapped azimuthal separation |Delta phi| in [0, pi] between MET and lepton [rad]",
    "ENG_dphi_met_tau": "Wrapped azimuthal separation |Delta phi| in [0, pi] between MET and tau [rad]",
    "ENG_deta_tau_lep": "Absolute pseudorapidity separation |eta_tau - eta_lep|",
    "ENG_pt_balance_vis_met": "Ratio of MET to scalar sum of visible tau and lepton p_T",
    "ENG_tau_lep_pt_asymmetry": "Normalized transverse momentum asymmetry (tau_pt - lep_pt) / (tau_pt + lep_pt)",
    "ENG_vis_to_mmc_mass_ratio": "Visible tau+lepton invariant mass divided by MMC Higgs mass estimate (NaN if MMC=-999)",
    "ENG_jet_ht_fraction": "Fraction of total scalar p_T carried by hadronic jets (PRI_jet_all_pt / DER_sum_pt)",
    "ENG_met_significance_proxy": "ATLAS MET significance proxy E_T^miss / sqrt(sum E_T) [GeV^(1/2)]",
    "ENG_log1p_tau_pt": "Log-compressed hadronic tau transverse momentum log(1 + PRI_tau_pt)",
    "ENG_log1p_lep_pt": "Log-compressed lepton transverse momentum log(1 + PRI_lep_pt)",
    "ENG_log1p_met": "Log-compressed missing transverse energy log(1 + PRI_met)",
    "ENG_log1p_sum_pt": "Log-compressed scalar transverse momentum sum log(1 + DER_sum_pt)",
}


def wrapped_delta_phi(phi_a: pd.Series | np.ndarray, phi_b: pd.Series | np.ndarray) -> np.ndarray:
    """Compute |Delta phi| wrapped onto [0, pi] respecting azimuthal 2*pi periodicity."""
    diff = np.abs(np.asarray(phi_a, dtype=float) - np.asarray(phi_b, dtype=float))
    return np.where(diff > np.pi, 2.0 * np.pi - diff, diff)


def engineer_physics_features(
    X: pd.DataFrame,
    sentinel: float = MISSING_SENTINEL,
) -> pd.DataFrame:
    """Compute strictly per-event, domain-informed particle physics features.

    All transformations operate purely row-wise on a single collision event's
    kinematics, guaranteeing zero cross-event or train/validation/test leakage.
    Any derived quantity involving an undefined ``-999.0`` input is explicitly
    set to ``-999.0`` (or ``np.nan`` before imputation) so downstream preprocessors
    handle missingness consistently.
    """
    df = X.copy()
    eps = 1e-6

    df["ENG_dphi_tau_lep"] = wrapped_delta_phi(df["PRI_tau_phi"], df["PRI_lep_phi"])
    df["ENG_dphi_met_lep"] = wrapped_delta_phi(df["PRI_met_phi"], df["PRI_lep_phi"])
    df["ENG_dphi_met_tau"] = wrapped_delta_phi(df["PRI_met_phi"], df["PRI_tau_phi"])
    df["ENG_deta_tau_lep"] = np.abs(df["PRI_tau_eta"] - df["PRI_lep_eta"])

    vis_pt_sum = df["PRI_tau_pt"] + df["PRI_lep_pt"]
    df["ENG_pt_balance_vis_met"] = df["PRI_met"] / np.maximum(vis_pt_sum, eps)
    df["ENG_tau_lep_pt_asymmetry"] = (df["PRI_tau_pt"] - df["PRI_lep_pt"]) / np.maximum(
        vis_pt_sum, eps
    )

    mmc_valid = df["DER_mass_MMC"] != sentinel
    df["ENG_vis_to_mmc_mass_ratio"] = np.where(
        mmc_valid,
        df["DER_mass_vis"] / np.maximum(df["DER_mass_MMC"], eps),
        sentinel,
    )

    df["ENG_jet_ht_fraction"] = df["PRI_jet_all_pt"] / np.maximum(df["DER_sum_pt"], eps)
    df["ENG_met_significance_proxy"] = df["PRI_met"] / np.sqrt(
        np.maximum(df["PRI_met_sumet"], eps)
    )

    df["ENG_log1p_tau_pt"] = np.log1p(np.maximum(df["PRI_tau_pt"], 0.0))
    df["ENG_log1p_lep_pt"] = np.log1p(np.maximum(df["PRI_lep_pt"], 0.0))
    df["ENG_log1p_met"] = np.log1p(np.maximum(df["PRI_met"], 0.0))
    df["ENG_log1p_sum_pt"] = np.log1p(np.maximum(df["DER_sum_pt"], 0.0))

    return df
