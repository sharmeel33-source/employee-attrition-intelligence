# Model cards

Two models on two datasets that are never mixed.

# 1. REAL: federal voluntary quit rates

**Purpose:** describe and predict how often groups of U.S. federal civilian employees resigned.
Learning and demonstration. **Out of scope:** any judgement about a person, unit or manager;
forecasting the effect of a policy; non-federal workforces.

**Data:** OPM Federal Workforce Data, downloaded 2026-12-28. Month-end headcounts (June and
December, June 2022 to June 2026) and separation records, July 2022 to September 2026.

**Target:** resignations (code `SC`) without the deferred resignation flag, per employee, per
half-year. The denominator is the average of the headcounts at the start and end. A record
counts if filed up to 3 months after the period ends.

**Groups:** agency (24 largest, rest together), occupational group (24 largest), age band,
length of federal service, work location (25 largest, "Elsewhere", "Withheld by OPM"). Which
names are kept was decided from the June 2022 headcount.

**Inputs:** the five group labels, headcount at the start of the period, and the group's rate
in the period before and in all earlier periods. Nothing from the predicted period.

**Methods:** two baselines, Poisson regression, gradient-boosted trees with Poisson loss.
The baseline and model with the lowest Poisson deviance over 2024-2025 were chosen before
January-June 2026 was scored: the all-earlier-periods baseline and the trees.

**Test result (1,478 agency x occupation x service groups of 100+):** trees miss by 0.483 quits
per 100, baseline 0.527, difference -0.044 (95% range -0.109 to +0.005, resampling agencies).
**Not clearly better.** Predicted 0.88 times the actual quits. Rank correlation 0.828 against
0.812. The tenth of employees ranked highest held 30.4% of quits against 30.2%.
Over 2024-2025: trees 0.553, baselines 0.615 and 0.631.

**Uncertainty:** observed rates carry exact 95% Poisson intervals. Predictions carry an 80%
range from counting noise plus the size of past misses; in the test period it held for 78% of
groups. A first version of this range, based on ratios of past misses, held for 94% and did not
narrow for large groups; it was replaced after the test coverage was seen. Point predictions and
scores were not affected.

**Limitations**
- The period is unusual: hiring freeze, Deferred Resignation Program, reductions in force.
  People who took the program are not quits here, but they changed who was left.
- Someone hired and gone within one period can be a quit without appearing in either headcount,
  so under-one-year rates run high. 2,400 of 355,198 quits fell in groups with no headcount and
  are left out.
- Age and service at separation can differ from the band at the snapshot.
- OPM withholds work location for about half of employees, mostly defence and law enforcement.
- OPM revises files and some months have missing submissions (see its data quality page).
- Associations only. Nothing here shows why anyone resigned.

# 2. FICTIONAL: individual prediction (IBM example)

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
