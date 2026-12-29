# Employee Attrition Intelligence System

**Live app:** https://attrition-intelligence-sharmeel.streamlit.app

Two separate things, never mixed:

| | **REAL: federal quit rates** | **FICTIONAL: the IBM example** |
|---|---|---|
| Data | U.S. federal civilian workforce, OPM | IBM HR Analytics demonstration dataset |
| Predicts | the voluntary quit **rate of a group** | the probability for **one made-up record** |
| Shows | rates, uncertainty, a baseline comparison | model comparison, SHAP, fairness testing |

> **The IBM data is fictional.** It was created by IBM data scientists for demonstration. It
> does not describe real employees or a real company, and nothing on those pages is evidence
> about any real workforce.

Neither is for decisions about people. Differences between groups are associations, not causes.

![Federal quit rates: what happened and what was predicted](assets/quit_rates.png)

## The REAL model
**Result: it does not clearly beat a simple baseline.** On January to June 2026, on 1,478
groups of 100 or more employees:

| Method | Miss, quits per 100 | Rank correlation | Predicted / actual quits |
|---|---|---|---|
| Baseline: the group's rate in the period before | 0.553 | 0.786 | 0.97 |
| Baseline: the group's rate over all earlier periods | 0.527 | 0.812 | 0.90 |
| Poisson regression | 0.549 | 0.813 | 0.85 |
| Gradient-boosted trees | **0.483** | 0.828 | 0.88 |

The trees miss by 0.044 less than the better baseline, but the 95% range of that difference
(-0.109 to +0.005) includes zero. All methods under-predicted or roughly matched the total, and
they rank groups about equally well.

- **Counted:** resignations (separation code `SC`). **Not counted:** deferred resignations,
  retirements, reductions in force, terminations, transfers.
- **Periods:** half-years. Each prediction learns from earlier periods only (targets from
  January 2023). Models were chosen on 2024 and 2025, then tested once on January to June 2026.
- **The period may be unusual:** 2025 had a hiring freeze, the Deferred Resignation Program and
  large staff cuts.
- Groups under 100 employees are never shown. Details: [model card](documentation/MODEL_CARD.md).

![Rate check: calibration and the baseline comparison](assets/quit_check.png)

The rest of this page, unless it says REAL, is about the fictional example.

![Overview of the fictional example: one dot per record](assets/home.png)

## The interface
Each page opens with one finding in plain words, then one large chart, then the detail. On
the Overview every record is a dot, regrouped by department, age, tenure or overtime;
leavers are filled apricot dots and the others hollow rose rings, so colour is not the only
difference. It works on a phone and respects the reduced-motion setting.

![Prediction: the profile on the left, the result on the right](assets/prediction_result.png)

## Features
- REAL: federal quit rates by agency, occupation, age band, length of service and location,
  with uncertainty, a group look-up and a CSV download
- Overview and filterable workforce analytics (distributions, rates, correlations, outliers)
- Five models compared with stratified cross-validation and tuning; selection by PR-AUC
- ROC and precision-recall curves, confusion matrices, threshold and calibration analysis
- Single-profile probability estimate with its contributing variables
- SHAP and permutation importance
- Fairness audit by gender, age group, department and job level, with confidence intervals
- Two feature sets: sensitive attributes excluded (default) or included
- CSV upload with validation; CSV, Excel and PDF exports without employee-level rows

## Measured results (fictional example)
Default model: Logistic Regression, sensitive attributes excluded. Held-out test set of 294
records, 47 leavers. ROC-AUC 0.831, PR-AUC 0.598.

| | **Standard (default)** | Find more leavers |
|---|---|---|
| Threshold | 0.411 (highest F1) | 0.154 (highest F2) |
| Test leavers found (of 47) | 24 | 34 |
| Test leavers missed | 23 | 13 |
| Test false alarms (flagged but stayed) | 13 | 50 |
| Precision / recall | 0.649 / 0.511 | 0.405 / 0.723 |
| Age-group gap in detected leavers (all 1,470 records) | 30 points | 39 points |
| Age-group gap in false alarms | 4 points | 13 points |

**The default misses about half of leavers on purpose.** Switching on "Find more leavers" in
the app (next to the results it changes) finds more, at the cost of many more false alarms and a wider age gap. See
[the model card](documentation/MODEL_CARD.md), [the fairness audit](documentation/FAIRNESS_AUDIT.md)
and [the experiments](documentation/EXPERIMENTS.md).

## Quick start (Windows)
Tested with Python 3.10 and 3.12.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\train.py      # optional: rebuild the saved models
.venv\Scripts\python -m streamlit run serve.py
```
On macOS or Linux use `.venv/bin/python`.

## Rebuilding the REAL results
The repository holds summed counts and saved results (about 3 MB), so the app downloads nothing.
```powershell
.venv\Scripts\python -m fedquits.build   # about 600 MB from data.opm.gov
.venv\Scripts\python -m fedquits.fit     # about 2 minutes, 900 MB of memory
```
OPM revises its files, so a rebuild may not match exactly.

## Tests
```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Layout
```
serve.py        start here: app.py with a themed loading page
app.py          navigation
views/          one file per page (quit_*.py are the REAL ones)
fedquits/       REAL: download, group, model and check the federal quit rates
attrition/      data, features, training, evaluation, explanation, fairness, reports
scripts/        train.py, experiments.py, download_data.py
tests/          unit and headless app tests
documentation/  architecture, methodology, model card and more
```

## Licence and data attribution
REAL: U.S. Office of Personnel Management, *Federal Workforce Data* (EHRI Status and Dynamics
datasets), [data.opm.gov](https://data.opm.gov), downloaded 2026-12-28. A work of the United
States government. OPM does not endorse this project.

FICTIONAL: Dataset obtained from
[IBM-Labs/employee-attrition-aif360](https://github.com/IBM-Labs/employee-attrition-aif360),
whose README lists it under the Open Database License and Database Contents License.
No licence has been chosen for this project's code yet.
