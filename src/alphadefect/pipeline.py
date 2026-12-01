"""Fitted, reusable versions of the v6 pipeline stages.

`preprocess_base` and `append_transductive_manifold` in the competition notebook
fit and transform in one call. Here each stage is split into fit/transform so a
trained pipeline can be saved and applied to new coils. Fitting on a training
frame and transforming a second frame gives the same numbers as the notebook.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import KNNImputer
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import QuantileTransformer, RobustScaler, StandardScaler

from .physics import _build_all_features

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

SEED = 42
SKEW_YEO_COLS = ["X1", "X39", "X46", "X47"]
WINSOR_COLS = ["X1", "X8", "X12", "X15", "X21", "X24", "X28", "X38", "X40", "X42", "X45", "X46", "X48"]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    _build_all_features(out)
    return out.copy()  # de-fragment after ~170 column inserts


class Winsorizer:
    def __init__(self, lo: float = 0.01, hi: float = 0.99):
        self.lo, self.hi = lo, hi

    def fit(self, X: np.ndarray) -> "Winsorizer":
        self.lo_ = np.nanquantile(X, self.lo, axis=0)
        self.hi_ = np.nanquantile(X, self.hi, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.lo_, self.hi_)


class PhysicsPreprocessor:
    """KNN imputation -> physics features -> winsorising -> quantile-normal -> robust scaling."""

    def __init__(self, feature_cols: list[str], all_feats: list[str]):
        self.feature_cols = feature_cols
        self.all_feats = all_feats

    def fit_transform(self, X_tr: pd.DataFrame) -> np.ndarray:
        X_tr = X_tr.copy()
        self.fcols_ = [c for c in self.feature_cols if c in X_tr.columns]
        self.imputer_ = KNNImputer(n_neighbors=5, weights="distance")
        X_tr[self.fcols_] = self.imputer_.fit_transform(X_tr[self.fcols_])
        _build_all_features(X_tr)

        self.winsor_cols_ = [c for c in WINSOR_COLS if c in X_tr.columns]
        self.winsor_ = None
        if self.winsor_cols_:
            self.winsor_ = Winsorizer(0.01, 0.99).fit(X_tr[self.winsor_cols_].values)
            X_tr[self.winsor_cols_] = self.winsor_.transform(X_tr[self.winsor_cols_].values)

        yeo = [c for c in SKEW_YEO_COLS if c in X_tr.columns]
        yeo += [c for c in self.all_feats if c in X_tr.columns
                and (c.endswith(("_std", "_range")) or c.startswith("I_"))]
        self.yeo_cols_ = list(dict.fromkeys(yeo))
        self.quantile_ = None
        if self.yeo_cols_:
            self.quantile_ = QuantileTransformer(output_distribution="normal", random_state=SEED)
            X_tr[self.yeo_cols_] = self.quantile_.fit_transform(X_tr[self.yeo_cols_])

        self.feats_ = [c for c in self.all_feats if c in X_tr.columns]
        self.scaler_ = RobustScaler()
        return self.scaler_.fit_transform(X_tr[self.feats_].values)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X = X.copy()
        for c in self.fcols_:
            if c not in X.columns:
                X[c] = np.nan
        X[self.fcols_] = self.imputer_.transform(X[self.fcols_])
        _build_all_features(X)
        if self.winsor_ is not None:
            X[self.winsor_cols_] = self.winsor_.transform(X[self.winsor_cols_].values)
        if self.quantile_ is not None:
            X[self.yeo_cols_] = self.quantile_.transform(X[self.yeo_cols_])
        return self.scaler_.transform(X[self.feats_].values)


class TransductiveManifold:
    """PCA / KMeans / IsolationForest / LOF features fitted on train + a reference (test) pool."""

    def fit(self, X_tr: np.ndarray, X_ref: np.ndarray) -> "TransductiveManifold":
        X_global = np.vstack([X_tr, X_ref])
        self.scaler_ = StandardScaler()
        X_sc = self.scaler_.fit_transform(X_global)
        self.pca_ = PCA(n_components=0.95, random_state=SEED).fit(X_sc)
        self.km_ = KMeans(n_clusters=10, random_state=SEED).fit(self.pca_.transform(X_sc))
        self.iso_ = IsolationForest(contamination=0.16, random_state=SEED, n_jobs=-1).fit(X_sc)
        self.lof_ = LocalOutlierFactor(n_neighbors=10, novelty=True, n_jobs=-1).fit(X_sc)
        return self

    def transform(self, X_raw: np.ndarray) -> np.ndarray:
        if X_raw.shape[0] == 0:
            return X_raw
        X_sc = self.scaler_.transform(X_raw)
        p = self.pca_.transform(X_sc)
        k = self.km_.transform(p)
        i = self.iso_.score_samples(X_sc).reshape(-1, 1)
        lof = self.lof_.score_samples(X_sc).reshape(-1, 1)
        return np.hstack([X_raw, p, k, i, lof])
