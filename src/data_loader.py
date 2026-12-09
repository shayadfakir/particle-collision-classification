"""Data loading utilities and official CERN schema definitions for ATLAS Higgs ML."""

from __future__ import annotations

from pathlib import Path
from typing import Final

import pandas as pd

from src import DATA_RAW_DIR

RAW_DATASET_FILENAME: Final[str] = "atlas-higgs-challenge-2014-v2.csv.gz"
DEFAULT_RAW_PATH: Final[Path] = DATA_RAW_DIR / RAW_DATASET_FILENAME
MISSING_SENTINEL: Final[float] = -999.0

IDENTIFIER_COL: Final[str] = "EventId"
WEIGHT_COL: Final[str] = "Weight"
TARGET_COL: Final[str] = "Label"
KAGGLE_SET_COL: Final[str] = "KaggleSet"
KAGGLE_WEIGHT_COL: Final[str] = "KaggleWeight"

DERIVED_FEATURES: Final[tuple[str, ...]] = (
    "DER_mass_MMC",
    "DER_mass_transverse_met_lep",
    "DER_mass_vis",
    "DER_pt_h",
    "DER_deltaeta_jet_jet",
    "DER_mass_jet_jet",
    "DER_prodeta_jet_jet",
    "DER_deltar_tau_lep",
    "DER_pt_tot",
    "DER_sum_pt",
    "DER_pt_ratio_lep_tau",
    "DER_met_phi_centrality",
    "DER_lep_eta_centrality",
)

PRIMITIVE_FEATURES: Final[tuple[str, ...]] = (
    "PRI_tau_pt",
    "PRI_tau_eta",
    "PRI_tau_phi",
    "PRI_lep_pt",
    "PRI_lep_eta",
    "PRI_lep_phi",
    "PRI_met",
    "PRI_met_phi",
    "PRI_met_sumet",
    "PRI_jet_num",
    "PRI_jet_leading_pt",
    "PRI_jet_leading_eta",
    "PRI_jet_leading_phi",
    "PRI_jet_subleading_pt",
    "PRI_jet_subleading_eta",
    "PRI_jet_subleading_phi",
    "PRI_jet_all_pt",
)

PHYSICS_FEATURES: Final[tuple[str, ...]] = DERIVED_FEATURES + PRIMITIVE_FEATURES

EXPECTED_COLUMNS: Final[tuple[str, ...]] = (
    (IDENTIFIER_COL,)
    + PHYSICS_FEATURES
    + (WEIGHT_COL, TARGET_COL, KAGGLE_SET_COL, KAGGLE_WEIGHT_COL)
)

FEATURE_DESCRIPTIONS: Final[dict[str, str]] = {
    "DER_mass_MMC": "Estimated mass m_H of the Higgs boson candidate via Missing Mass Calculator [GeV]",
    "DER_mass_transverse_met_lep": "Transverse mass between missing transverse energy and lepton [GeV]",
    "DER_mass_vis": "Invariant mass of the hadronic tau and the lepton [GeV]",
    "DER_pt_h": "Modulus of vector sum of transverse momentum of tau, lepton, and MET [GeV]",
    "DER_deltaeta_jet_jet": "Absolute pseudorapidity separation between two jets (undefined if PRI_jet_num <= 1)",
    "DER_mass_jet_jet": "Invariant mass of the two leading jets (undefined if PRI_jet_num <= 1) [GeV]",
    "DER_prodeta_jet_jet": "Product of pseudorapidities of two leading jets (undefined if PRI_jet_num <= 1)",
    "DER_deltar_tau_lep": "Delta-R separation sqrt(d_eta^2 + d_phi^2) between hadronic tau and lepton",
    "DER_pt_tot": "Modulus of vector sum of MET and p_T of tau, lepton, and up to two jets [GeV]",
    "DER_sum_pt": "Scalar sum of p_T moduli of tau, lepton, and all jets [GeV]",
    "DER_pt_ratio_lep_tau": "Ratio of lepton p_T to hadronic tau p_T",
    "DER_met_phi_centrality": "Centrality of azimuthal angle of MET vector w.r.t. tau and lepton",
    "DER_lep_eta_centrality": "Centrality of lepton pseudorapidity w.r.t. two jets (undefined if PRI_jet_num <= 1)",
    "PRI_tau_pt": "Transverse momentum p_T of the hadronic tau [GeV]",
    "PRI_tau_eta": "Pseudorapidity eta of the hadronic tau",
    "PRI_tau_phi": "Azimuthal angle phi of the hadronic tau [rad]",
    "PRI_lep_pt": "Transverse momentum p_T of the lepton (electron or muon) [GeV]",
    "PRI_lep_eta": "Pseudorapidity eta of the lepton",
    "PRI_lep_phi": "Azimuthal angle phi of the lepton [rad]",
    "PRI_met": "Missing transverse energy E_T^miss [GeV]",
    "PRI_met_phi": "Azimuthal angle phi of missing transverse energy [rad]",
    "PRI_met_sumet": "Total transverse energy measured in the detector [GeV]",
    "PRI_jet_num": "Number of jets (0, 1, 2, or 3; values >= 3 capped at 3)",
    "PRI_jet_leading_pt": "Transverse momentum p_T of leading jet (undefined if PRI_jet_num == 0) [GeV]",
    "PRI_jet_leading_eta": "Pseudorapidity eta of leading jet (undefined if PRI_jet_num == 0)",
    "PRI_jet_leading_phi": "Azimuthal angle phi of leading jet (undefined if PRI_jet_num == 0) [rad]",
    "PRI_jet_subleading_pt": "Transverse momentum p_T of subleading jet (undefined if PRI_jet_num <= 1) [GeV]",
    "PRI_jet_subleading_eta": "Pseudorapidity eta of subleading jet (undefined if PRI_jet_num <= 1)",
    "PRI_jet_subleading_phi": "Azimuthal angle phi of subleading jet (undefined if PRI_jet_num <= 1) [rad]",
    "PRI_jet_all_pt": "Scalar sum of transverse momenta of all jets [GeV]",
}


def load_raw_dataset(
    raw_path: Path | str | None = None,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Load the official ATLAS Higgs Challenge gzipped CSV without modifying disk files.

    Parameters
    ----------
    raw_path:
        Optional path to ``atlas-higgs-challenge-2014-v2.csv.gz``. Defaults to ``data/raw/``.
    nrows:
        Optional row cap for quick smoke checks or unit tests.

    Returns
    -------
    pd.DataFrame
        Raw dataframe preserving original identifiers, weights, labels, and ``-999.0`` sentinels.
    """
    path = Path(raw_path) if raw_path is not None else DEFAULT_RAW_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Official CERN dataset not found at '{path}'. "
            "Run `python download_data.py` first to acquire the raw dataset."
        )

    df = pd.read_csv(path, compression="gzip", nrows=nrows)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected official columns: {missing_cols}")
    return df


def encode_binary_target(labels: pd.Series) -> pd.Series:
    """Map CERN string labels ('s' -> 1, 'b' -> 0) to integer binary targets."""
    mapping = {"b": 0, "s": 1}
    unknown = set(labels.unique()) - set(mapping.keys())
    if unknown:
        raise ValueError(f"Unexpected label values encountered: {sorted(unknown)}")
    return labels.map(mapping).astype("int8")
