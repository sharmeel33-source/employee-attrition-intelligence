# Model card

> **Trained on fictional data** (IBM HR Analytics demonstration dataset). Not real
> employee data. The model is not valid for any real workforce.

**Model:** logistic regression, C=3.0, in a scikit-learn pipeline with engineered ratios,
flags and averages. Default variant excludes Age, Gender and MaritalStatus. Threshold 0.154
(highest F2 on training data).

## Intended use
Learning and demonstration of an attrition analysis workflow with human oversight.

## Out of scope
Hiring, dismissal, promotion, pay or performance decisions; ranking or labelling
individuals; monitoring; any use on real people.

## Test performance (294 records, 47 leavers)
Accuracy 0.786, precision 0.405, recall 0.723, F1 0.519, ROC-AUC 0.831, PR-AUC 0.598,
Brier 0.095. Confusion: 34 true positives, 50 false positives, 13 false negatives, 197 true
negatives. **Most people the model flags stayed** (about 6 in 10). With so few leavers,
expect these figures to move by several points on another split.

## What changed from the first version, and what it cost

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

The extra features improve how well people are ranked, but on their own they find the same
24 leavers. All the extra leavers come from the lower threshold, and so do the extra false
alarms and the wider age gap. PR-AUC on the test set did not improve, although it did in
cross-validation on the training data (see EXPERIMENTS.md). Accuracy is now below the 0.840
scored by predicting that nobody leaves; that is expected when missed leavers are weighted
more heavily than false alarms.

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
- Misses about 3 in 10 leavers, and most flags are false alarms.
- Correlated income and tenure variables make individual attributions unstable.
- Error rates differ across age groups and job levels, more than before (FAIRNESS_AUDIT.md).
