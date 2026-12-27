"""Loading, validation and data-quality reporting."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import pandas as pd

from . import config

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_ROWS = 100_000


class DataError(ValueError):
    """Raised when input data cannot be used at all."""


@dataclass
class ValidationResult:
    errors: list[str] = field(default_factory=list)    # block analysis
    warnings: list[str] = field(default_factory=list)  # inform, do not block

    @property
    def ok(self) -> bool:
        return not self.errors


def read_csv(source) -> pd.DataFrame:
    """Read a CSV from a path, bytes or file-like object. The source is never modified."""
    if isinstance(source, bytes):
        if len(source) > MAX_UPLOAD_BYTES:
            raise DataError(f"File exceeds {MAX_UPLOAD_BYTES // 1024 // 1024} MB.")
        if b"\x00" in source:
            raise DataError("File looks binary, not a text CSV.")
        source = io.BytesIO(source)
    try:
        frame = pd.read_csv(source, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise DataError("The file is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataError(f"Could not parse the file as UTF-8 CSV: {exc}") from exc
    if frame.empty:
        raise DataError("The file has a header but no rows.")
    if len(frame) > MAX_UPLOAD_ROWS:
        raise DataError(f"More than {MAX_UPLOAD_ROWS:,} rows.")
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame


def load_dataset(path=config.DATA_PATH) -> pd.DataFrame:
    """Load the bundled dataset and fail loudly if it does not match the schema."""
    frame = read_csv(path)
    result = validate(frame, require_target=True)
    if not result.ok:
        raise DataError("; ".join(result.errors))
    return frame


def target_vector(frame: pd.DataFrame) -> pd.Series:
    return (frame[config.TARGET] == "Yes").astype(int)


def validate(frame: pd.DataFrame, require_target: bool = False) -> ValidationResult:
    result = ValidationResult()
    missing = [c for c in config.FEATURES if c not in frame.columns]
    if missing:
        result.errors.append(f"Missing required columns: {', '.join(missing)}")
    has_target = config.TARGET in frame.columns
    if require_target and not has_target:
        result.errors.append(f"Missing target column '{config.TARGET}'.")
    if has_target:
        values = frame[config.TARGET]
        bad = sorted({str(v) for v in values.dropna().unique()} - {"Yes", "No"})
        if bad:
            result.errors.append(f"Target must be Yes/No; found: {', '.join(bad[:5])}")
        if values.isna().any():
            result.errors.append(f"Target has {int(values.isna().sum())} missing values.")

    for column in config.NUMERIC_FEATURES:
        if column not in frame.columns:
            continue
        numeric = pd.to_numeric(frame[column], errors="coerce")
        non_numeric = int((numeric.isna() & frame[column].notna()).sum())
        if non_numeric:
            result.errors.append(f"{column}: {non_numeric} non-numeric values.")
        low, high = config.NUMERIC_RANGES[column]
        outside = int(((numeric < low) | (numeric > high)).sum())
        if outside:
            result.errors.append(f"{column}: {outside} values outside {low} to {high}.")

    for column, allowed in config.CATEGORIES.items():
        if column not in frame.columns:
            continue
        unknown = sorted({str(v) for v in frame[column].dropna().unique()} - set(allowed))
        if unknown:
            result.warnings.append(
                f"{column}: unknown categories {', '.join(unknown[:5])} "
                "(the model treats them as no category)."
            )

    missing_cells = int(frame.reindex(columns=config.FEATURES).isna().sum().sum()) if not missing else 0
    if missing_cells:
        result.warnings.append(f"{missing_cells} missing feature values (imputed by the pipeline).")
    duplicates = _duplicate_count(frame)
    if duplicates:
        result.warnings.append(f"{duplicates} duplicate rows (ignoring the employee identifier).")
    for name, count in consistency_checks(frame).items():
        if count:
            result.warnings.append(f"{count} rows where {name}.")
    return result


def _duplicate_count(frame: pd.DataFrame) -> int:
    return int(frame.drop(columns=["EmployeeNumber"], errors="ignore").duplicated().sum())


def consistency_checks(frame: pd.DataFrame) -> dict[str, int]:
    rules = {
        "YearsAtCompany exceeds TotalWorkingYears": ("YearsAtCompany", "TotalWorkingYears"),
        "YearsInCurrentRole exceeds YearsAtCompany": ("YearsInCurrentRole", "YearsAtCompany"),
        "YearsSinceLastPromotion exceeds YearsAtCompany": ("YearsSinceLastPromotion", "YearsAtCompany"),
        "YearsWithCurrManager exceeds YearsAtCompany": ("YearsWithCurrManager", "YearsAtCompany"),
    }
    out = {}
    for name, (left, right) in rules.items():
        if left in frame.columns and right in frame.columns:
            a = pd.to_numeric(frame[left], errors="coerce")
            b = pd.to_numeric(frame[right], errors="coerce")
            out[name] = int((a > b).sum())
    return out


def outlier_report(frame: pd.DataFrame) -> pd.DataFrame:
    """IQR rule per numeric column. An outlier is unusual, not necessarily wrong."""
    rows = []
    for column in config.NUMERIC_FEATURES:
        if column not in frame.columns:
            continue
        series = pd.to_numeric(frame[column], errors="coerce").dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < low) | (series > high)).sum()) if iqr > 0 else 0
        rows.append({"column": column, "lower_fence": low, "upper_fence": high,
                     "outliers": count, "share": count / len(series)})
    columns = ["column", "lower_fence", "upper_fence", "outliers", "share"]
    return pd.DataFrame(rows, columns=columns).sort_values("outliers", ascending=False,
                                                           ignore_index=True)


def quality_report(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per column: type, missingness and cardinality. No record values."""
    return pd.DataFrame({
        "column": frame.columns,
        "dtype": [str(t) for t in frame.dtypes],
        "missing": frame.isna().sum().to_numpy(),
        "missing_share": frame.isna().mean().to_numpy(),
        "unique": frame.nunique().to_numpy(),
    })


def attrition_by(frame: pd.DataFrame, column: str) -> pd.DataFrame:
    """Headcount, leavers and attrition rate for each value of a column."""
    grouped = frame.assign(_left=target_vector(frame)).groupby(column, observed=True)["_left"]
    out = grouped.agg(employees="size", leavers="sum", rate="mean").reset_index()
    return out
