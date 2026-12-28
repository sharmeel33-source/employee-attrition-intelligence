# Employee Attrition Intelligence System

> **The data is fictional.** The IBM HR Analytics Employee Attrition dataset was created by
> IBM data scientists for demonstration. It does not describe real employees or a real
> company, and no result here is evidence about any real workforce.

A People Analytics application that explores attrition patterns, compares classifiers,
explains model output with SHAP and audits error rates across groups. It is built for
human-supervised research and planning, never for decisions about individuals.

![Overview: the finding, then one dot per fictional record](assets/home.png)

## The interface
Each page opens with one finding in plain words, then one large chart, then the detail. On
the Overview every record is a dot, regrouped by department, age, tenure or overtime;
leavers are filled apricot dots and the others hollow rose rings, so colour is not the only
difference. It works on a phone and respects the reduced-motion setting.

![Prediction: the profile on the left, the result on the right](assets/prediction_result.png)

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
Python 3.10 or newer.

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\train.py      # optional: the app trains on first run
.venv\Scripts\python -m streamlit run serve.py
```
On macOS or Linux use `.venv/bin/python`.

## Tests
```powershell
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

## Layout
```
serve.py        start here: app.py with a themed loading page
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
