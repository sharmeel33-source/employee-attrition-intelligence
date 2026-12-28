# Employee Attrition Intelligence System

> **The data is fictional.** The IBM HR Analytics Employee Attrition dataset was created by
> IBM data scientists for demonstration. It does not describe real employees or a real
> company, and no result here is evidence about any real workforce.

A People Analytics application that explores attrition patterns, compares classifiers,
explains model output with SHAP and audits error rates across groups. It is built for
human-supervised research and planning, never for decisions about individuals.

![Executive overview](assets/home.png)

## Features
- Overview and filterable workforce analytics (distributions, rates, correlations, outliers)
- Five models compared with stratified cross-validation and tuning; selection by PR-AUC
- ROC and precision-recall curves, confusion matrices, threshold and calibration analysis
- Single-profile probability estimate with its contributing variables
- SHAP and permutation importance
- Fairness audit by gender, age group, department and job level, with confidence intervals
- Two feature sets: sensitive attributes excluded (default) or included
- CSV upload with validation; CSV, Excel and PDF exports without employee-level rows

## Measured results
Default model: Logistic Regression, sensitive attributes excluded, threshold 0.154 chosen on
training data to weigh a missed leaver more heavily than a false alarm.

| Held-out test set (294 records, 47 leavers) | Before | After |
|---|---|---|
| Leavers found | 24 | **34** |
| Leavers missed | 23 | **13** |
| False alarms (flagged but stayed) | 14 | **50** |
| Recall | 0.511 | **0.723** |
| Precision | 0.632 | **0.405** |
| ROC-AUC | 0.802 | 0.831 |
| PR-AUC | 0.603 | 0.598 |
| Age-group gap in detected leavers (all 1,470 records) | 31 points | **39 points** |

"Before" is the first version of this project. The model now finds more leavers, but **most
of the people it flags stayed**, and the age gap widened. The ML Laboratory page shows other
cut-offs. See [the model card](documentation/MODEL_CARD.md),
[the fairness audit](documentation/FAIRNESS_AUDIT.md) and
[the experiments](documentation/EXPERIMENTS.md).

## Quick start (Windows)
Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\train.py      # optional: the app trains on first run
.venv\Scripts\python -m streamlit run app.py
```
On macOS or Linux use `.venv/bin/python`.

## Tests
```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Layout
```
app.py          navigation
views/          one file per page
attrition/      data, features, training, evaluation, explanation, fairness, reports
scripts/        train.py, experiments.py, download_data.py
tests/          unit and headless app tests
documentation/  architecture, methodology, model card and more
```

## Licence and data attribution
Dataset obtained from
[IBM-Labs/employee-attrition-aif360](https://github.com/IBM-Labs/employee-attrition-aif360),
whose README lists it under the Open Database License and Database Contents License.
No licence has been chosen for this project's code yet.
