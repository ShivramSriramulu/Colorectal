"""Metadata preprocessing pipeline."""

import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from .config import METADATA_NUMERIC, METADATA_CATEGORICAL, OUTPUTS_DIR


class MetadataPreprocessor:
    """
    Preprocess metadata: numeric (median impute + standard scale), categorical (mode impute + one-hot).
    """

    def __init__(self):
        self.numeric_imputer_ = None
        self.scaler_ = None
        self.cat_imputer_ = None
        self.cat_columns_ = []
        self.numeric_columns_ = []
        self.feature_names_out_ = []
        self._cat_dummies_ = {}
        self._fitted = False

    def fit(self, df: pd.DataFrame) -> "MetadataPreprocessor":
        """Fit on dataframe. Uses METADATA_FEATURES from config."""
        numeric_cols = [c for c in METADATA_NUMERIC if c in df.columns]
        cat_cols = [c for c in METADATA_CATEGORICAL if c in df.columns]
        self.numeric_columns_ = numeric_cols
        self.cat_columns_ = cat_cols

        # Numeric: median impute + standard scale
        if numeric_cols:
            self.numeric_imputer_ = SimpleImputer(strategy="median")
            X_num = self.numeric_imputer_.fit_transform(df[numeric_cols])
            self.scaler_ = StandardScaler()
            self.scaler_.fit(X_num)
            self.feature_names_out_ = list(numeric_cols)
        else:
            self.feature_names_out_ = []

        # Categorical: mode impute + one-hot (drop first category per column)
        if cat_cols:
            self.cat_imputer_ = SimpleImputer(strategy="most_frequent")
            X_cat_raw = self.cat_imputer_.fit_transform(df[cat_cols])
            for i, col in enumerate(cat_cols):
                vals = pd.Series(X_cat_raw[:, i]).astype(str).fillna("__MISSING__")
                uniq = sorted(vals.unique())
                self._cat_dummies_[col] = uniq
                for v in uniq[1:]:
                    self.feature_names_out_.append(f"{col}__{v}")
        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform to feature matrix. Returns (n_samples, n_features)."""
        if not self._fitted:
            raise RuntimeError("Preprocessor not fitted")
        parts = []

        if self.numeric_columns_:
            X_num = self.numeric_imputer_.transform(df[self.numeric_columns_])
            X_num = self.scaler_.transform(X_num)
            parts.append(X_num)

        if self.cat_columns_:
            X_cat_raw = self.cat_imputer_.transform(df[self.cat_columns_])
            onehot_parts = []
            for i, col in enumerate(self.cat_columns_):
                uniq = self._cat_dummies_[col]
                vals = pd.Series(X_cat_raw[:, i]).astype(str).fillna("__MISSING__")
                oh = np.zeros((len(vals), len(uniq) - 1))
                for j, v in enumerate(vals):
                    idx = uniq.index(v) if v in uniq else 0
                    if idx > 0:
                        oh[j, idx - 1] = 1
                onehot_parts.append(oh)
            parts.append(np.hstack(onehot_parts))
        return np.hstack(parts).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    @property
    def n_features_(self) -> int:
        return len(self.feature_names_out_)


def save_preprocessor(preprocessor: MetadataPreprocessor, path: Optional[Path] = None) -> Path:
    path = path or OUTPUTS_DIR / "metadata_preprocessor.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(preprocessor, f)
    return path


def load_preprocessor(path: Optional[Path] = None) -> MetadataPreprocessor:
    path = path or OUTPUTS_DIR / "metadata_preprocessor.pkl"
    with open(path, "rb") as f:
        return pickle.load(f)
