# Experiments: finding more leavers and narrowing the age gap

The IBM HR Analytics Employee Attrition dataset is FICTIONAL. It was created by IBM data scientists for demonstration and does not describe real employees or a real company. No result here is evidence about any real workforce.

Written by `scripts/experiments.py`. **Training split only** (1176 rows,
190 leavers); the test split was not used to choose anything. Figures are
means over 5 repeats of 5-fold cross-validation.

## 1. Model changes

Rule set in advance: adopt only if PR-AUC rises by at least 0.01.

| candidate | PR-AUC | PR-AUC change | ROC-AUC | recall | precision | missed | false alarms |
|---|---|---|---|---|---|---|---|
| Logistic regression, original features | 0.629 | 0.000 | 0.834 | 0.733 | 0.443 | 51 | 177 |
| Logistic regression, original + balanced weights | 0.610 | -0.019 | 0.829 | 0.742 | 0.418 | 49 | 202 |
| Logistic regression, extra features | 0.648 | 0.019 | 0.838 | 0.745 | 0.467 | 48 | 169 |
| Logistic regression, extra features + balanced | 0.630 | 0.002 | 0.832 | 0.745 | 0.432 | 48 | 188 |
| Random forest | 0.518 | -0.111 | 0.791 | 0.789 | 0.322 | 40 | 321 |
| Random forest, balanced class weights | 0.516 | -0.113 | 0.788 | 0.774 | 0.322 | 43 | 314 |
| Gradient boosting | 0.565 | -0.064 | 0.806 | 0.771 | 0.350 | 44 | 276 |

Changes are measured against the first row. The sections below use the adopted
model (with the extra features).

**Result:** adopted: Logistic regression, extra features

The recall and precision columns use the same threshold rule for every candidate, so
a change there is a change in the model, not in the cut-off. Class weights mainly
shift the probabilities upwards; moving the threshold does the same job without
distorting them.

## 2. Threshold: missed leavers against false alarms

Adopted model, out-of-fold predictions on the training split.

| rule | threshold | leavers found | leavers missed | false alarms | recall | precision | false alarms per leaver found |
|---|---|---|---|---|---|---|---|
| Highest F1 (standard, default) | 0.286 | 122 | 68 | 88 | 0.642 | 0.581 | 0.721 |
| Highest F2 (find more leavers) | 0.206 | 142 | 48 | 173 | 0.747 | 0.451 | 1.218 |
| Find at least 60% of leavers | 0.314 | 114 | 76 | 72 | 0.600 | 0.613 | 0.632 |
| Find at least 70% of leavers | 0.241 | 133 | 57 | 128 | 0.700 | 0.510 | 0.962 |
| Find at least 80% of leavers | 0.137 | 152 | 38 | 284 | 0.800 | 0.349 | 1.868 |
| Find at least 90% of leavers | 0.058 | 171 | 19 | 529 | 0.900 | 0.244 | 3 |

Finding more leavers always costs more false alarms. F1 is the default because the lower
F2 threshold also widens the age gap; it is offered as "find more leavers". The age-gap
figures below are measured at the F2 threshold.

## 3. Features that stand in for age

Age is not a model input. All remaining features together still explain
**52%** of the variation in age.

| feature | share of age variation explained |
|---|---|
| TotalWorkingYears | 0.481 |
| JobLevel | 0.274 |
| MonthlyIncome | 0.264 |
| JobRole | 0.187 |
| NumCompaniesWorked | 0.095 |
| YearsAtCompany | 0.094 |
| YearsInCurrentRole | 0.042 |
| YearsSinceLastPromotion | 0.041 |

## 4. Ways to narrow the age-group gap

Rule set in advance: adopt only if the gap in detected leavers falls by at least
5 points and PR-AUC falls by no more than 0.02. No option
uses a different threshold for different ages.

| option | PR-AUC | recall | age gap (detected) | age gap (false alarms) | gap cut | PR-AUC cost | meets rule |
|---|---|---|---|---|---|---|---|
| Adopted model | 0.648 | 0.745 | 0.387 | 0.122 | 0.000 | 0.000 | no |
| Drop strong age proxies (TotalWorkingYears, JobLevel, MonthlyIncome, JobRole) | 0.546 | 0.772 | 0.292 | 0.076 | 0.096 | 0.101 | no |
| Reweigh training rows (age used in training only) | 0.624 | 0.748 | 0.345 | 0.046 | 0.043 | 0.023 | no |
| Stronger regularisation (C=0.01) | 0.589 | 0.797 | 0.361 | 0.295 | 0.026 | 0.059 | no |

## 5. How much can each group be trusted?

Detected share of leavers by age group, with 95% Wilson intervals. Groups with fewer
than 10 leavers are marked unreliable.

| group | n | leavers | true_positive_rate | tpr_low | tpr_high | reliable |
|---|---|---|---|---|---|---|
| 30-39 | 497 | 75 | 0.707 | 0.596 | 0.798 | True |
| 40-49 | 282 | 26 | 0.654 | 0.462 | 0.806 | True |
| 50+ | 139 | 15 | 0.467 | 0.248 | 0.699 | True |
| Under 30 | 258 | 74 | 0.878 | 0.785 | 0.935 | True |
