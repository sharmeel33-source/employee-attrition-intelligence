"""Readable names for the raw column and field names, used wherever the app shows them.

Only what is displayed changes: data, models and calculations keep the raw names. A name
that is not listed (for example, a column from an uploaded file) is shown as it is.
"""
from __future__ import annotations

import pandas as pd

LABELS = {
    # dataset columns
    "Age": "Age", "Attrition": "Attrition", "BusinessTravel": "Business travel",
    "DailyRate": "Daily rate", "Department": "Department", "DistanceFromHome": "Distance from home",
    "Education": "Education level", "EducationField": "Education field",
    "EmployeeCount": "Employee count", "EmployeeNumber": "Employee number",
    "EnvironmentSatisfaction": "Environment satisfaction", "Gender": "Gender",
    "HourlyRate": "Hourly rate", "JobInvolvement": "Job involvement", "JobLevel": "Job level",
    "JobRole": "Job role", "JobSatisfaction": "Job satisfaction",
    "MaritalStatus": "Marital status", "MonthlyIncome": "Monthly income",
    "MonthlyRate": "Monthly rate", "NumCompaniesWorked": "Companies worked for",
    "Over18": "Over 18", "OverTime": "Overtime", "PercentSalaryHike": "Last salary rise (%)",
    "PerformanceRating": "Performance rating",
    "RelationshipSatisfaction": "Relationship satisfaction", "StandardHours": "Standard hours",
    "StockOptionLevel": "Stock option level", "TotalWorkingYears": "Total working years",
    "TrainingTimesLastYear": "Training sessions last year", "WorkLifeBalance": "Work-life balance",
    "YearsAtCompany": "Years at company", "YearsInCurrentRole": "Years in current role",
    "YearsSinceLastPromotion": "Years since promotion",
    "YearsWithCurrManager": "Years with current manager",
    # worked out by the model
    "TenureShareOfCareer": "Share of career at this company",
    "PromotionWaitShare": "Share of time here since promotion",
    "ManagerTenureShare": "Share of time here with this manager",
    "IncomePerJobLevel": "Income per job level", "LogIncome": "Monthly income (log scale)",
    "EmployersPerYear": "Employers per working year", "SatisfactionMean": "Average satisfaction",
    "LowSatisfactionCount": "Low satisfaction scores", "NewStarter": "New starter",
    "NoStockOptions": "No stock options", "OverTimeAndNewStarter": "New starter on overtime",
    # tables
    "accuracy": "Accuracy", "attribute": "Grouped by", "brier": "Brier score", "column": "Column",
    "count": "Records", "dtype": "Type", "employees": "Employees", "f1": "F1", "f1-score": "F1",
    "false alarms": "False alarms", "false_negative_rate": "Leavers missed",
    "false_positive_rate": "Stayers flagged", "field": "Field", "finding": "Finding",
    "flagged_rate": "Share flagged", "fn": "Leavers missed", "found": "Leavers found",
    "fp": "False alarms", "fpr_high": "Stayers flagged, high 95%",
    "fpr_low": "Stayers flagged, low 95%", "group": "Group", "leavers": "Leavers",
    "level": "Level", "lower_fence": "Lower limit", "mean_predicted": "Average estimate",
    "measure": "Measure", "missed": "Leavers missed", "missing": "Missing",
    "missing_share": "Share missing", "mode": "Setting", "model": "Model", "n": "Records",
    "observed_rate": "Share who left", "outliers": "Unusual rows", "pr_auc": "PR-AUC",
    "precision": "Precision", "rate": "Share who left", "recall": "Recall",
    "reliable": "Large enough to judge", "roc_auc": "ROC-AUC", "rule": "Rule",
    "selected": "Selected", "share": "Share of rows", "support": "Records",
    "test leavers found": "Test leavers found", "test leavers missed": "Test leavers missed",
    "test false alarms": "Test false alarms", "threshold": "Threshold",
    "tn": "Stayed, not flagged", "tp": "Leavers found", "tpr_high": "Leavers found, high 95%",
    "tpr_low": "Leavers found, low 95%", "true_positive_rate": "Leavers found",
    "unique": "Distinct values", "upper_fence": "Upper limit", "value": "Value",
    "cv_pr_auc": "CV PR-AUC", "cv_pr_auc_std": "CV PR-AUC spread", "cv_roc_auc": "CV ROC-AUC",
    "cv_f1": "CV F1", "cv_precision": "CV precision", "cv_recall": "CV recall",
    "cv_accuracy": "CV accuracy", "test_threshold": "Threshold", "test_accuracy": "Accuracy",
    "test_precision": "Precision", "test_recall": "Recall", "test_f1": "F1",
    "test_roc_auc": "ROC-AUC", "test_pr_auc": "PR-AUC", "test_brier": "Brier score",
    "gap in detected leavers": "Gap in detected leavers (points)",
    "gap in false alarms": "Gap in false alarms (points)",
    # model metadata
    "trained_at_utc": "Trained at (UTC)", "python": "Python", "scikit_learn": "scikit-learn",
    "numpy": "NumPy", "seed": "Random seed", "pipeline_version": "Pipeline version",
    "rows": "Rows", "quick_mode": "Quick mode", "data_notice": "Data notice",
    "variant": "Feature set", "selected_model": "Selected model", "parameters": "Settings",
    "threshold_mode": "Threshold setting", "train_rows": "Training records",
    "test_rows": "Test records", "features": "Features",
}
VALUES = {"Non-Travel": "No travel", "Travel_Rarely": "Travels rarely",
          "Travel_Frequently": "Travels often"}
# Table columns whose cells are themselves names to translate.
NAME_CELLS = ("column", "variable", "field", "measure")


def label(name) -> str:
    return LABELS.get(str(name), str(name))


def inline(name) -> str:
    """The label in the middle of a sentence."""
    text = label(name)
    return text[:1].lower() + text[1:]


def value(item):
    return VALUES.get(item, item) if isinstance(item, str) else item


def table(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy of a table with readable column names and cells."""
    out = frame.copy()
    for column in out.columns:
        if column in NAME_CELLS:
            out[column] = out[column].map(label)
        elif not pd.api.types.is_numeric_dtype(out[column]):
            out[column] = out[column].map(value)
    out.columns = [label(c) for c in out.columns]
    return out
