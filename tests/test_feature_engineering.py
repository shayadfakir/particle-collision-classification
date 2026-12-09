"""Unit tests for domain-informed physics feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_loader import MISSING_SENTINEL, PHYSICS_FEATURES
from src.feature_engineering import (
    ENGINEERED_FEATURE_DESCRIPTIONS,
    engineer_physics_features,
    wrapped_delta_phi,
)


def _sample_events() -> pd.DataFrame:
    rng = np.random.default_rng(99)
    n = 12
    data: dict[str, object] = {}
    for col in PHYSICS_FEATURES:
        if col == "PRI_jet_num":
            data[col] = rng.integers(0, 4, size=n)
        elif "phi" in col:
            data[col] = rng.uniform(-np.pi, np.pi, size=n)
        elif "eta" in col:
            data[col] = rng.normal(0.0, 1.5, size=n)
        else:
            data[col] = rng.uniform(10.0, 150.0, size=n)
    df = pd.DataFrame(data)
    df.iloc[0, df.columns.get_loc("DER_mass_MMC")] = MISSING_SENTINEL
    return df


def test_wrapped_delta_phi_bounds_and_periodicity() -> None:
    dphi = wrapped_delta_phi(np.array([3.1, -3.1, 0.5]), np.array([-3.1, 3.1, -0.5]))
    expected_wrap = 2.0 * np.pi - 6.2
    np.testing.assert_allclose(dphi, [expected_wrap, expected_wrap, 1.0], atol=1e-12)
    assert np.all((dphi >= 0.0) & (dphi <= np.pi))


def test_engineer_physics_features_adds_expected_columns_and_sentinel() -> None:
    df = _sample_events()
    out = engineer_physics_features(df)

    for col in ENGINEERED_FEATURE_DESCRIPTIONS:
        assert col in out.columns

    assert out.loc[0, "ENG_vis_to_mmc_mass_ratio"] == MISSING_SENTINEL
    assert out["ENG_tau_lep_pt_asymmetry"].between(-1.0, 1.0).all()
    assert (out["ENG_met_significance_proxy"] >= 0.0).all()
    assert (out["ENG_log1p_tau_pt"] >= 0.0).all()
    assert (out["ENG_log1p_met"] >= 0.0).all()


def test_feature_engineering_is_strictly_row_wise() -> None:
    df1 = _sample_events()
    df2 = df1.copy()
    df2.iloc[1:, :] = df2.iloc[1:, :] * 3.0 + 5.0

    out1 = engineer_physics_features(df1)
    out2 = engineer_physics_features(df2)
    pd.testing.assert_series_equal(out1.iloc[0], out2.iloc[0])
