"""Feature engineering and preprocessing, all inside a scikit-learn pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

# new column -> (numerator, denominator); the denominator gets +1 to avoid division by zero.
ENGINEERED = {
    "TenureShareOfCareer": ("YearsAtCompany", "TotalWorkingYears"),
    "PromotionWaitShare": ("YearsSinceLastPromotion", "YearsAtCompany"),
    "ManagerTenureShare": ("YearsWithCurrManager", "YearsAtCompany"),
}


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Row-wise ratios. Stateless, so it cannot leak information between rows."""

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for name, (top, bottom) in ENGINEERED.items():
            if top in out.columns and bottom in out.columns:
                out[name] = out[top] / (out[bottom] + 1)
        return out

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_)
        names += [n for n, (a, b) in ENGINEERED.items() if a in names and b in names]
        return np.asarray(names, dtype=object)


def feature_list(variant: str) -> list[str]:
    if variant not in config.VARIANTS:
        raise ValueError(f"Unknown variant: {variant}")
    if variant == "without_sensitive":
        return [f for f in config.FEATURES if f not in config.SENSITIVE_FEATURES]
    return list(config.FEATURES)


def prepare_input(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Select model columns and give them consistent dtypes."""
    out = frame.loc[:, features].copy()
    for column in features:
        if column in config.NUMERIC_RANGES:
            out[column] = pd.to_numeric(out[column], errors="coerce").astype(float)
        else:
            out[column] = out[column].astype(object).where(out[column].notna(), np.nan)
    return out


def build_preprocessor(features: list[str]) -> Pipeline:
    numeric = [f for f in features if f in config.NUMERIC_RANGES]
    numeric += [n for n, (a, b) in ENGINEERED.items() if a in features and b in features]
    categorical = [f for f in features if f in config.CATEGORIES]
    columns = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), categorical),
    ], verbose_feature_names_out=False)
    return Pipeline([("ratios", RatioFeatures()), ("columns", columns)])


def source_column(encoded_name: str) -> str:
    """Map an encoded column such as 'JobRole_Manager' back to 'JobRole'."""
    for column in config.CATEGORIES:
        if encoded_name.startswith(column + "_"):
            return column
    return encoded_name
