# Model card

> **Trained on fictional data** (IBM HR Analytics demonstration dataset). Not real
> employee data. The model is not valid for any real workforce.

**Model:** logistic regression, C=0.3, in a scikit-learn pipeline. Default variant excludes
Age, Gender and MaritalStatus. Threshold 0.359.

## Intended use
Learning and demonstration of an attrition analysis workflow with human oversight.

## Out of scope
Hiring, dismissal, promotion, pay or performance decisions; ranking or labelling
individuals; monitoring; any use on real people.

## Test performance (294 records, 47 leavers)
Accuracy 0.874, precision 0.632, recall 0.511, F1 0.565, ROC-AUC 0.802, PR-AUC 0.603,
Brier 0.098. Confusion: 24 true positives, 14 false positives, 23 false negatives, 233 true
negatives. With so few leavers, expect these to move by several points on another split.

## Calibration (test, 8 equal-count bins)
Mean predicted / observed: 0.00/0.05, 0.02/0.00, 0.03/0.08, 0.06/0.11, 0.09/0.11,
0.15/0.14, 0.26/0.16, 0.59/0.62. Very low estimates understate the observed rate somewhat.

## Most influential variables (mean |SHAP|, log-odds)
OverTime 0.72, TotalWorkingYears 0.64, StockOptionLevel 0.44, EnvironmentSatisfaction 0.41,
ManagerTenureShare 0.41, JobRole 0.35. These are associations, not causes.

## Limitations
- Fictional data with no documented generating process and no time dimension.
- Misses about half of leavers at the chosen threshold.
- Correlated tenure variables make individual coefficients and attributions unstable.
- Error rates differ across age groups and job levels (see FAIRNESS_AUDIT.md).
