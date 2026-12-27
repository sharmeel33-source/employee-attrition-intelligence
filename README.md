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
Default model: Logistic Regression (C=0.3), sensitive attributes excluded, threshold 0.359
chosen on training data. Held-out test set of 294 records:

| ROC-AUC | PR-AUC | Precision | Recall | F1 | Accuracy | Brier |
|---|---|---|---|---|---|---|
| 0.802 | 0.603 | 0.632 | 0.511 | 0.565 | 0.874 | 0.098 |

The majority-class baseline scores 0.840 accuracy while finding no leavers. The model
misses about half of them; see `documentation/MODEL_CARD.md`.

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
scripts/        train.py, download_data.py
tests/          unit and headless app tests
documentation/  architecture, methodology, model card and more
```

## Licence and data attribution
Dataset obtained from
[IBM-Labs/employee-attrition-aif360](https://github.com/IBM-Labs/employee-attrition-aif360),
whose README lists it under the Open Database License and Database Contents License.
No licence has been chosen for this project's code yet.
