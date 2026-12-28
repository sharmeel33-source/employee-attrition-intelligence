# Model card

> **Trained on fictional data** (IBM HR Analytics demonstration dataset). Not real
> employee data. The model is not valid for any real workforce.

**Model:** logistic regression, C=3.0, in a scikit-learn pipeline with engineered ratios,
flags and averages. Default variant excludes Age, Gender and MaritalStatus. Default
threshold 0.411 (highest F1 on training data), with an optional lower one.

## Why the default threshold is the higher one
**This is a fairness decision, not a better score.** The lower threshold finds 10 more of the
47 test leavers, and would be the better choice if finding leavers were all that mattered.
It also raises false alarms from 13 to 50 and widens the age-group gap from 30 to 39 points.
The default accepts that more leavers are missed (23 instead of 13) to flag fewer people
wrongly and treat age groups less unequally. The default is **not fair** either: a 30-point
gap remains.

| | **Standard (default)** | Find more leavers |
|---|---|---|
| Threshold | 0.411 (highest F1) | 0.154 (highest F2) |
| Test leavers found (of 47) | 24 | 34 |
| Test leavers missed | 23 | 13 |
| Test false alarms (flagged but stayed) | 13 | 50 |
| Precision / recall | 0.649 / 0.511 | 0.405 / 0.723 |
| Age-group gap in detected leavers (all 1,470 records) | 30 points | 39 points |
| Age-group gap in false alarms | 4 points | 13 points |

## Intended use
Learning and demonstration of an attrition analysis workflow with human oversight.

## Out of scope
Hiring, dismissal, promotion, pay or performance decisions; ranking or labelling
individuals; monitoring; any use on real people.

## Test performance at the default threshold (294 records, 47 leavers)
Accuracy 0.878, precision 0.649, recall 0.511, F1 0.571, ROC-AUC 0.831, PR-AUC 0.598,
Brier 0.095. Confusion: 24 true positives, 13 false positives, 23 false negatives, 234 true
negatives. With so few leavers, expect these to move by several points on another split.

Compared with the first version of this model (threshold 0.359, fewer features), the default
finds the same 24 leavers with one fewer false alarm. ROC-AUC rose from 0.802 to 0.831;
test PR-AUC did not improve (0.603 to 0.598), although it did in cross-validation.

## Calibration (test, 8 equal-count bins)
Mean predicted / observed: 0.00/0.05, 0.01/0.03, 0.02/0.00, 0.04/0.05, 0.07/0.14,
0.14/0.11, 0.28/0.24, 0.66/0.65.

## Most influential variables (mean |SHAP|, log-odds)
LogIncome 2.11, JobLevel 0.98, MonthlyIncome 0.91, OverTime 0.83, JobRole 0.72,
NoStockOptions 0.72, TotalWorkingYears 0.59, IncomePerJobLevel 0.48. Several of these are
built from income or job level and pull against each other, so **do not read the individual
income values as effects**. These are associations, not causes.

## Limitations
- Fictional data with no documented generating process and no time dimension.
- Misses about half of leavers by default; in "find more leavers" mode most flags are false alarms.
- Correlated income and tenure variables make individual attributions unstable.
- Error rates differ across age groups and job levels (FAIRNESS_AUDIT.md).
