"""Settings for the REAL-data quit-rate model. Nothing here touches the fictional IBM data.

The choices below were fixed before any test-period result was looked at.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CELLS_PATH = ROOT / "data" / "opm" / "cells.parquet"
META_PATH = ROOT / "data" / "opm" / "meta.json"
RESULTS_PATH = ROOT / "data" / "opm" / "results.json"
ROWS_PATH = ROOT / "data" / "opm" / "test_predictions.parquet"
RAW_DIR = ROOT / "data" / "opm" / "raw"  # downloads, never committed

API = "https://data.opm.gov/api/v1/files"
CREDIT = ("U.S. Office of Personnel Management, Federal Workforce Data (EHRI Status and Dynamics "
          "datasets), https://data.opm.gov. A work of the United States government.")

# Six-month periods: (name, first month, last month, snapshot before, snapshot at the end)
PERIODS = [
    ("Jul-Dec 2022", "202207", "202212", "202206", "202212"),
    ("Jan-Jun 2023", "202301", "202306", "202212", "202306"),
    ("Jul-Dec 2023", "202307", "202312", "202306", "202312"),
    ("Jan-Jun 2024", "202401", "202406", "202312", "202406"),
    ("Jul-Dec 2024", "202407", "202412", "202406", "202412"),
    ("Jan-Jun 2025", "202501", "202506", "202412", "202506"),
    ("Jul-Dec 2025", "202507", "202512", "202506", "202512"),
    ("Jan-Jun 2026", "202601", "202606", "202512", "202606"),
]
NAMES = [p[0] for p in PERIODS]
TEST_PERIOD = len(PERIODS) - 1          # Jan-Jun 2026: looked at once, after choosing
VALIDATION_PERIODS = [3, 4, 5, 6]       # each predicted from earlier periods only
FIRST_TARGET = 1                        # period 0 only supplies "the period before"
LAG_MONTHS = 3                          # records filed up to this long after a period count

QUIT_CODE = "SC"                        # voluntary resignation; DRP exits are removed as well

DIMENSIONS = {"agency": "Agency", "occupation": "Occupation", "age": "Age band",
              "service": "Length of federal service", "location": "Work location"}
AGE_ORDER = ["Under 30", "30-39", "40-49", "50-59", "60 or over", "Not stated"]
SERVICE_ORDER = ["Under 1 year", "1-2 years", "3-4 years", "5-9 years", "10-19 years",
                 "20 years or more", "Not stated"]
TOP_AGENCIES, TOP_OCCUPATIONS, TOP_LOCATIONS = 24, 24, 25  # ranked on the first snapshot
WITHHELD = "Withheld by OPM"

MIN_GROUP = 100      # smaller groups are never shown or scored
SMOOTHING = 50       # pseudo-employees at the overall rate, for a group's past rate
EVALUATION_GROUP = ["agency", "occupation", "service"]  # the groups the scores are measured on
