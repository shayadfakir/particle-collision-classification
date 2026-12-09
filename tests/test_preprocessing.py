"""Unit tests for leakage-free preprocessing and physics feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import EXPECTED_COLUMNS, MISSING_SENTINEL, PHYSICS_FEATURES
from src.feature_engineering import engineer_physics_features, wrapped_delta_phi
from src.preprocessing import (
    AtlasPhysicsPreprocessor,
    compute_balanced_physics_weights,
    create_stratified_splits,
)


def _make_synthetic_dataframe(n_rows: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data: dict[str, object] = {"EventId": np.arange(1, n_rows + 1)}
    for col in PHYSICS_FEATURES:
        if col == "PRI_jet_num":
            data[col] = rng.integers(0, 4, size=n_rows)
        elif "phi" in col:
            data[col] = rng.uniform(-np.pi, np.pi, size=n_rows)
        elif "eta" in col:
            data[col] = rng.normal(0.0, 1.5, size=n_rows)
        else:
            data[col] = rng.uniform(10.0, 200.0, size=n_rows)

    df = pd.DataFrame(data)
    # Inject -999.0 sentinels matching ATLAS structural jet/MMC rules
    df.loc[df["PRI_jet_num"] == 0, ["PRI_jet_leading_pt", "PRI_jet_leading_eta", "PRI_jet_leading_phi"]] = (
        MISSING_SENTINEL
    )
    df.loc[
        df["PRI_jet_num"] <= 1,
        [
            "PRI_jet_subleading_pt",
            "PRI_jet_subleading_eta",
            "PRI_jet_subleading_phi",
            "DER_deltaeta_jet_jet",
            "DER_mass_jet_jet",
            "DER_prodeta_jet_jet",
            "DER_lep_eta_centrality",
        ],
    ] = MISSING_SENTINEL
    df.iloc[:10, df.columns.get_loc("DER_mass_MMC")] = MISSING_SENTINEL

    df["Weight"] = rng.uniform(0.001, 2.0, size=n_rows)
    df["Label"] = np.where(np.arange(n_rows) % 3 == 0, "s", "b")
    df["KaggleSet"] = "t"
    df["KaggleWeight"] = df["Weight"]
    return df[list(EXPECTED_COLUMNS)]


def test_wrapped_delta_phi_periodicity() -> None:
    dphi = wrapped_delta_phi(np.array([3.1, -3.1]), np.array([-3.1, 3.1]))
    expected = 2.0 * np.pi - 6.2
    np.testing.assert_allclose(dphi, [expected, expected], atol=1e-12)


def test_feature_engineering_propagates_mmc_sentinel() -> None:
    df = _make_synthetic_dataframe(20)
    X_eng = engineer_physics_features(df[list(PHYSICS_FEATURES)])
    mmc_missing = df["DER_mass_MMC"] == MISSING_SENTINEL
    assert np.all(X_eng.loc[mmc_missing, "ENG_vis_to_mmc_mass_ratio"] == MISSING_SENTINEL)
    assert np.all(X_eng["ENG_dphi_tau_lep"].between(0.0, np.pi))


def test_preprocessor_no_leakage_from_validation() -> None:
    df = _make_synthetic_dataframe(60)
    splits = create_stratified_splits(df, train_frac=0.6, val_frac=0.2, test_frac=0.2)

    assert "EventId" not in splits.X_train.columns
    assert "Weight" not in splits.X_train.columns
    assert "Label" not in splits.X_train.columns

    # Extreme shift in validation set must NOT alter fitted training medians or means
    X_val_extreme = splits.X_val.copy()
    X_val_extreme["DER_mass_MMC"] = 99999.0

    prep1 = AtlasPhysicsPreprocessor(scale_features=True).fit(splits.X_train)
    prep2 = AtlasPhysicsPreprocessor(scale_features=True).fit(splits.X_train)

    tr1 = prep1.transform(splits.X_test)
    _ = prep2.transform(X_val_extreme)
    tr2 = prep2.transform(splits.X_test)

    pd.testing.assert_frame_equal(tr1, tr2)
    assert not tr1.isna().any().any()
    assert "IND_mass_MMC_missing" in tr1.columns


def test_balanced_physics_weights_equal_class_mass() -> None:
    y = np.array([1, 1, 0, 0, 0, 0])
    w = np.array([0.1, 0.3, 2.0, 4.0, 1.0, 3.0])
    w_bal = compute_balanced_physics_weights(y, w)
    assert w_bal[y == 1].sum() == pytest.approx(w_bal[y == 0].sum())
    assert w_bal.sum() == pytest.approx(len(y))
