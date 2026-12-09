"""Leakage-free preprocessing pipeline for the ATLAS Higgs ML dataset."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.data_loader import (
    IDENTIFIER_COL,
    MISSING_SENTINEL,
    PHYSICS_FEATURES,
    TARGET_COL,
    WEIGHT_COL,
    encode_binary_target,
)


@dataclass
class SplitData:
    """Container separating model features from identifiers, targets, and physics weights."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    w_train: np.ndarray
    w_val: np.ndarray
    w_test: np.ndarray
    id_train: np.ndarray
    id_val: np.ndarray
    id_test: np.ndarray
    val_weight_scale: float
    test_weight_scale: float


def create_stratified_splits(
    df: pd.DataFrame,
    feature_cols: Sequence[str] | None = None,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
    test_frac: float = 0.20,
    random_state: int = 42,
) -> SplitData:
    """Create reproducible stratified train/validation/held-out-test splits.

    Identifiers (``EventId``) and event weights (``Weight``, ``KaggleWeight``) are
    explicitly excluded from ``X_*`` to prevent target/simulation leakage.
    Weight scale factors (``total_weight / split_weight`` or ``1 / split_frac``)
    preserve absolute expected luminosity yields when computing AMS on subsets.
    """
    if not np.isclose(train_frac + val_frac + test_frac, 1.0):
        raise ValueError("train_frac + val_frac + test_frac must equal 1.0.")

    cols = list(feature_cols) if feature_cols is not None else list(PHYSICS_FEATURES)
    y_all = encode_binary_target(df[TARGET_COL]).to_numpy()
    w_all = df[WEIGHT_COL].to_numpy(dtype=float)
    ids_all = df[IDENTIFIER_COL].to_numpy(dtype=np.int64)
    X_all = df[cols].copy()

    # Stratify by both binary label and jet multiplicity regime when all strata are sufficiently populated
    strat_key = (df[TARGET_COL].astype(str) + "_" + df["PRI_jet_num"].astype(str)).to_numpy()
    _, counts = np.unique(strat_key, return_counts=True)
    if np.min(counts) < 5:
        strat_key = y_all

    X_train, X_temp, y_train, y_temp, w_train, w_temp, id_train, id_temp, strat_train, strat_temp = (
        train_test_split(
            X_all,
            y_all,
            w_all,
            ids_all,
            strat_key,
            test_size=(val_frac + test_frac),
            stratify=strat_key,
            random_state=random_state,
        )
    )

    _, temp_counts = np.unique(strat_temp, return_counts=True)
    second_strat = strat_temp if np.min(temp_counts) >= 2 else y_temp

    rel_test = test_frac / (val_frac + test_frac)
    X_val, X_test, y_val, y_test, w_val, w_test, id_val, id_test = train_test_split(
        X_temp,
        y_temp,
        w_temp,
        id_temp,
        test_size=rel_test,
        stratify=second_strat,
        random_state=random_state,
    )

    return SplitData(
        X_train=X_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        w_train=w_train,
        w_val=w_val,
        w_test=w_test,
        id_train=id_train,
        id_val=id_val,
        id_test=id_test,
        val_weight_scale=1.0 / val_frac,
        test_weight_scale=1.0 / test_frac,
    )


class AtlasPhysicsPreprocessor(BaseEstimator, TransformerMixin):
    """Leakage-free sklearn-compatible preprocessor for ATLAS collision features.

    Steps executed in strict fit/transform separation:
    1. Replace ``-999.0`` physics sentinels with ``np.nan``.
    2. Optionally append non-redundant structural missingness indicator flags
       (MMC convergence failure, 0-jet leading-jet absence, <=1-jet subleading-jet absence).
    3. Impute missing continuous values using training-fold medians.
    4. Optionally standardize features (zero mean, unit variance) using training-fold statistics.
    """

    def __init__(
        self,
        sentinel: float = MISSING_SENTINEL,
        add_missing_indicators: bool = True,
        scale_features: bool = False,
    ) -> None:
        self.sentinel = sentinel
        self.add_missing_indicators = add_missing_indicators
        self.scale_features = scale_features

    def _replace_sentinels_and_add_flags(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        df = df.replace(self.sentinel, np.nan)

        if self.add_missing_indicators:
            if "DER_mass_MMC" in df.columns:
                df["IND_mass_MMC_missing"] = df["DER_mass_MMC"].isna().astype(np.float32)
            if "PRI_jet_leading_pt" in df.columns:
                df["IND_jet_leading_missing"] = df["PRI_jet_leading_pt"].isna().astype(np.float32)
            if "PRI_jet_subleading_pt" in df.columns:
                df["IND_jet_subleading_missing"] = (
                    df["PRI_jet_subleading_pt"].isna().astype(np.float32)
                )
        return df

    def fit(self, X: pd.DataFrame, y: np.ndarray | None = None) -> "AtlasPhysicsPreprocessor":
        """Fit imputer (and optional scaler) exclusively on training features."""
        prepared = self._replace_sentinels_and_add_flags(X)
        self.feature_names_in_: list[str] = list(X.columns)
        self.output_feature_names_: list[str] = list(prepared.columns)

        self.imputer_ = SimpleImputer(strategy="median")
        imputed = self.imputer_.fit_transform(prepared)

        self.scaler_: StandardScaler | None = None
        if self.scale_features:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(imputed)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted sentinel replacement, indicator flags, imputation, and scaling."""
        if not hasattr(self, "imputer_"):
            raise RuntimeError("AtlasPhysicsPreprocessor must be fitted before calling transform().")
        prepared = self._replace_sentinels_and_add_flags(X)
        # Align columns to training schema
        prepared = prepared[self.output_feature_names_]
        transformed = self.imputer_.transform(prepared)
        if self.scaler_ is not None:
            transformed = self.scaler_.transform(transformed)
        return pd.DataFrame(transformed, columns=self.output_feature_names_, index=X.index)


def compute_balanced_physics_weights(
    y: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Normalize signal and background training weights to equal total mass (50/50 balance).

    Preserves relative event-level importance within each class while preventing
    the much smaller Higgs signal cross-section (~692 vs ~411,000 weighted background events)
    from overwhelming unweighted or weighted gradient updates.
    """
    y_arr = np.asarray(y, dtype=int)
    w_arr = np.asarray(weights, dtype=float)
    out = np.zeros_like(w_arr, dtype=float)

    sig_mask = y_arr == 1
    bg_mask = y_arr == 0
    sig_sum = float(w_arr[sig_mask].sum())
    bg_sum = float(w_arr[bg_mask].sum())
    total_events = float(len(y_arr))

    if sig_sum <= 0 or bg_sum <= 0:
        raise ValueError("Both signal and background classes must have positive total weight.")

    out[sig_mask] = w_arr[sig_mask] * (0.5 * total_events / sig_sum)
    out[bg_mask] = w_arr[bg_mask] * (0.5 * total_events / bg_sum)
    return out
