"""Paths, schema and constants shared by the whole project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "emp_attrition.csv"
MODEL_PATH = ROOT / "models" / "attrition_bundle.joblib"
SEED = 42
TARGET = "Attrition"

FICTIONAL_NOTICE = (
    "The IBM HR Analytics Employee Attrition dataset is FICTIONAL. It was created by "
    "IBM data scientists for demonstration and does not describe real employees or a "
    "real company. No result here is evidence about any real workforce."
)

# Columns that carry no modelling information: a row identifier and three constants.
DROP_COLUMNS = ["EmployeeNumber", "EmployeeCount", "Over18", "StandardHours"]

CATEGORIES = {
    "BusinessTravel": ["Non-Travel", "Travel_Rarely", "Travel_Frequently"],
    "Department": ["Human Resources", "Research & Development", "Sales"],
    "EducationField": [
        "Human Resources", "Life Sciences", "Marketing", "Medical", "Other",
        "Technical Degree",
    ],
    "Gender": ["Female", "Male"],
    "JobRole": [
        "Healthcare Representative", "Human Resources", "Laboratory Technician",
        "Manager", "Manufacturing Director", "Research Director",
        "Research Scientist", "Sales Executive", "Sales Representative",
    ],
    "MaritalStatus": ["Divorced", "Married", "Single"],
    "OverTime": ["No", "Yes"],
}

# Plausible numeric ranges (inclusive). Wider than the training data on purpose.
NUMERIC_RANGES = {
    "Age": (16, 80), "DailyRate": (0, 100_000), "DistanceFromHome": (0, 500),
    "Education": (1, 5), "EnvironmentSatisfaction": (1, 4), "HourlyRate": (0, 10_000),
    "JobInvolvement": (1, 4), "JobLevel": (1, 5), "JobSatisfaction": (1, 4),
    "MonthlyIncome": (0, 1_000_000), "MonthlyRate": (0, 1_000_000),
    "NumCompaniesWorked": (0, 50), "PercentSalaryHike": (0, 100),
    "PerformanceRating": (1, 4), "RelationshipSatisfaction": (1, 4),
    "StockOptionLevel": (0, 3), "TotalWorkingYears": (0, 65),
    "TrainingTimesLastYear": (0, 50), "WorkLifeBalance": (1, 4),
    "YearsAtCompany": (0, 65), "YearsInCurrentRole": (0, 65),
    "YearsSinceLastPromotion": (0, 65), "YearsWithCurrManager": (0, 65),
}

NUMERIC_FEATURES = list(NUMERIC_RANGES)
CATEGORICAL_FEATURES = list(CATEGORIES)
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Attributes that are sensitive or commonly protected in employment decisions.
SENSITIVE_FEATURES = ["Age", "Gender", "MaritalStatus"]

VARIANTS = {
    "without_sensitive": "Sensitive attributes excluded (default)",
    "all_features": "All attributes included",
}
DEFAULT_VARIANT = "without_sensitive"
