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


_SATISFACTION = ("EnvironmentSatisfaction", "JobSatisfaction", "RelationshipSatisfaction",
                 "WorkLifeBalance")

# new column -> (columns it needs, row-wise calculation). Adopted because they raised
# cross-validated PR-AUC on the training split: see documentation/EXPERIMENTS.md.
DERIVED = {
    "IncomePerJobLevel": (("MonthlyIncome", "JobLevel"), lambda d: d["MonthlyIncome"] / d["JobLevel"]),
    "LogIncome": (("MonthlyIncome",), lambda d: np.log1p(d["MonthlyIncome"])),
    "EmployersPerYear": (("NumCompaniesWorked", "TotalWorkingYears"),
                         lambda d: d["NumCompaniesWorked"] / (d["TotalWorkingYears"] + 1)),
    "SatisfactionMean": (_SATISFACTION, lambda d: d[list(_SATISFACTION)].mean(axis=1)),
    "LowSatisfactionCount": (_SATISFACTION,
                             lambda d: (d[list(_SATISFACTION)] <= 2).sum(axis=1).astype(float)),
    "NewStarter": (("YearsAtCompany",), lambda d: (d["YearsAtCompany"] <= 2).astype(float)),
    "NoStockOptions": (("StockOptionLevel",), lambda d: (d["StockOptionLevel"] == 0).astype(float)),
    "OverTimeAndNewStarter": (("OverTime", "YearsAtCompany"),
                              lambda d: ((d["OverTime"] == "Yes") & (d["YearsAtCompany"] <= 2)).astype(float)),
}


def engineered_names(columns, extra: bool = True) -> list[str]:
    """The engineered columns that can be built from these inputs."""
    names = [n for n, pair in ENGINEERED.items() if set(pair) <= set(columns)]
    if extra:
        names += [n for n, (needs, _) in DERIVED.items() if set(needs) <= set(columns)]
    return names


class RatioFeatures(BaseEstimator, TransformerMixin):
    """Ratios, averages and flags. Row-wise and stateless, so nothing leaks between rows."""

    def __init__(self, extra: bool = True):
        self.extra = extra

    def fit(self, X, y=None):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        for name in engineered_names(X.columns, self.extra):
            if name in ENGINEERED:
                top, bottom = ENGINEERED[name]
                out[name] = out[top] / (out[bottom] + 1)
            else:
                out[name] = DERIVED[name][1](out)
        return out

    def get_feature_names_out(self, input_features=None):
        names = list(self.feature_names_in_)
        return np.asarray(names + engineered_names(names, self.extra), dtype=object)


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


def build_preprocessor(features: list[str], extra: bool = True) -> Pipeline:
    numeric = [f for f in features if f in config.NUMERIC_RANGES]
    numeric += engineered_names(features, extra)
    categorical = [f for f in features if f in config.CATEGORIES]
    columns = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("encode", OneHotEncoder(handle_unknown="ignore",
                                                   sparse_output=False))]), categorical),
    ], verbose_feature_names_out=False)
    return Pipeline([("ratios", RatioFeatures(extra)), ("columns", columns)])


def source_column(encoded_name: str) -> str:
    """Map an encoded column such as 'JobRole_Manager' back to 'JobRole'."""
    for column in config.CATEGORIES:
        if encoded_name.startswith(column + "_"):
            return column
    return encoded_name
