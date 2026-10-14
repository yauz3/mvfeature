"""Train-only tabular preprocessing.

Everything here is learned from the training fold and then applied unchanged
to new data: which columns are numeric, which are constant or duplicated, and
the per-column medians used for imputation.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd


class TabularPreprocessor:
    def __init__(self, drop_constant: bool = True, drop_duplicates: bool = True):
        self.drop_constant = drop_constant
        self.drop_duplicates = drop_duplicates

    # ------------------------------------------------------------------ fit
    def fit(self, X, feature_names=None):
        arr, names = self._to_array(X, feature_names, fitting=True)
        self.n_features_in_ = arr.shape[1]
        self.feature_names_in_ = names

        arr = np.where(np.isfinite(arr), arr, np.nan)
        all_nan = np.all(np.isnan(arr), axis=0)
        with np.errstate(all="ignore"):
            med = np.nanmedian(arr, axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        keep = ~all_nan

        filled = np.where(np.isnan(arr), med[None, :], arr)
        if self.drop_constant:
            keep &= filled.max(axis=0) > filled.min(axis=0)
        self.duplicate_of_ = {}          # dropped column name -> identical column that was kept
        if self.drop_duplicates:
            seen = {}
            for j in np.flatnonzero(keep):
                key = hashlib.blake2b(
                    np.ascontiguousarray(filled[:, j]).tobytes(), digest_size=12
                ).digest()
                if key in seen:
                    keep[j] = False
                    self.duplicate_of_[names[j]] = names[seen[key]]
                else:
                    seen[key] = j

        self.kept_idx_ = np.flatnonzero(keep)
        if self.kept_idx_.size == 0:
            raise ValueError("No usable (numeric, non-constant) feature left after preprocessing.")
        self.medians_ = med[self.kept_idx_].astype(np.float32)
        self.feature_names_out_ = [names[j] for j in self.kept_idx_]
        self.n_dropped_ = int(self.n_features_in_ - self.kept_idx_.size)
        return self

    # ------------------------------------------------------------ transform
    def transform(self, X):
        arr, _ = self._to_array(X, None, fitting=False)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {arr.shape[1]} features, but the model was fitted with {self.n_features_in_}."
            )
        out = arr[:, self.kept_idx_].astype(np.float32, copy=True)
        bad = ~np.isfinite(out)
        if bad.any():
            out[bad] = np.broadcast_to(self.medians_, out.shape)[bad]
        return np.ascontiguousarray(out)

    def transform_raw(self, X):
        """Kept columns without imputation (NaN where missing); for fold-internal imputation."""
        arr, _ = self._to_array(X, None, fitting=False)
        out = arr[:, self.kept_idx_].astype(np.float32, copy=True)
        out[~np.isfinite(out)] = np.nan
        return out

    def fit_transform(self, X, feature_names=None):
        return self.fit(X, feature_names).transform(X)

    # -------------------------------------------------------------- helpers
    def _to_array(self, X, feature_names, fitting):
        if isinstance(X, pd.DataFrame):
            if fitting:
                num = X.select_dtypes(include=[np.number, bool])
                self._df_columns_ = list(num.columns)
                if not self._df_columns_:
                    raise ValueError("X has no numeric columns.")
                return num.to_numpy(dtype=np.float32), [str(c) for c in num.columns]
            cols = getattr(self, "_df_columns_", None)
            if cols is None:
                return X.to_numpy(dtype=np.float32), None
            missing = [c for c in cols if c not in X.columns]
            if missing:
                raise ValueError(
                    f"{len(missing)} feature(s) seen during fit are missing, e.g. {missing[:5]}"
                )
            return X[cols].to_numpy(dtype=np.float32), None
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError("X must be 2-dimensional.")
        if fitting:
            self._df_columns_ = None
            if feature_names is None:
                feature_names = [f"x{j}" for j in range(arr.shape[1])]
            elif len(feature_names) != arr.shape[1]:
                raise ValueError("feature_names length does not match X.shape[1].")
            return arr, [str(f) for f in feature_names]
        return arr, None
