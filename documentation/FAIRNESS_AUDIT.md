# Fairness audit

Fictional data: this demonstrates a method and says nothing about real groups.
Out-of-fold predictions for all 1,470 records, default model, **default threshold 0.411**.
TPR is the share of leavers detected; FPR is the share of stayers wrongly flagged.

| Group | n | Leavers | Flagged | TPR (95% interval) | FPR | Precision |
|---|---|---|---|---|---|---|
| Female | 588 | 87 | 14.3% | 60.9% (50.4-70.5) | 6.2% | 63.1% |
| Male | 882 | 150 | 12.5% | 48.7% (40.8-56.6) | 5.1% | 66.4% |
| Under 30 | 326 | 91 | 24.2% | 64.8% (54.6-73.9) | 8.5% | 74.7% |
| 30-39 | 622 | 89 | 10.9% | 48.3% (38.2-58.5) | 4.7% | 63.2% |
| 40-49 | 349 | 34 | 9.2% | 47.1% (31.5-63.3) | 5.1% | 50.0% |
| 50+ | 173 | 23 | 8.7% | 34.8% (18.8-55.1) | 4.7% | 53.3% |
| Human Resources | 63 | 12 | 15.9% | 58.3% (32.0-80.7) | 5.9% | 70.0% |
| Research & Development | 961 | 133 | 10.8% | 47.4% (39.1-55.8) | 5.0% | 60.6% |
| Sales | 446 | 92 | 17.9% | 60.9% (50.7-70.2) | 6.8% | 70.0% |
| Job level 1 | 543 | 143 | 23.8% | 60.8% (52.7-68.5) | 10.5% | 67.4% |
| Job level 2 | 534 | 52 | 8.6% | 51.9% (38.7-64.9) | 3.9% | 58.7% |
| Job level 3 | 218 | 32 | 5.0% | 25.0% (13.3-42.1) | 1.6% | 72.7% |
| Job level 4* | 106 | 5 | 5.7% | 60.0% (23.1-88.2) | 3.0% | 50.0% |
| Job level 5* | 69 | 5 | 2.9% | 20.0% (3.6-62.4) | 1.6% | 50.0% |

\* too few leavers (under 10) to judge.

## Findings
- **Age:** detection falls from 65% (under 30) to 35% (50+), a gap of **30 points** (95%
  interval about 7 to 48), although Age is not a model input. The 50+ figure rests on 23
  leavers, so the size is uncertain.
- **Job level:** level 3 detection (25%) is well below level 1 (61%).
- **Gender:** 12 points in detection, with overlapping intervals.
- **Including the sensitive attributes** leaves the age gap at 30 points.
- **On the test set alone** only "under 30" and "30-39" have 10 or more leavers, so the age
  gap cannot be judged from the test set.

## The two thresholds
| | **Standard (default)** | Find more leavers |
|---|---|---|
| Threshold | 0.411 (highest F1) | 0.154 (highest F2) |
| Test leavers found (of 47) | 24 | 34 |
| Test leavers missed | 23 | 13 |
| Test false alarms (flagged but stayed) | 13 | 50 |
| Precision / recall | 0.649 / 0.511 | 0.405 / 0.723 |
| Age-group gap in detected leavers (all 1,470 records) | 30 points | 39 points |
| Age-group gap in false alarms | 4 points | 13 points |

The lower threshold is offered as "find more leavers". It is off by default because of the
two bottom rows and the false alarms. Neither setting uses a different threshold by age.

## Proxies for age and attempts to reduce the gap
All other features together explain about half of the variation in age; total working years
alone explains 48%, job level 27%, monthly income 26%, job role 19%.

Measured at the lower (F2) threshold, where the gap is largest. Tried on training data only,
with limits set in advance (cut the gap by 5 points or more,
lose no more than 0.02 PR-AUC). Cross-validated figures:

| Option | Age gap | PR-AUC | Verdict |
|---|---|---|---|
| Current model, measured at the F2 threshold | 39 points | 0.648 | |
| Drop the four strongest age proxies | 29 points | 0.546 | too much accuracy lost |
| Reweigh training rows by age group and outcome | 34 points | 0.624 | narrowly missed both limits |
| Stronger regularisation | 36 points | 0.589 | missed both limits |

**The gap remains.** No option uses a different threshold by age. Reweighing is the closest
candidate if a smaller gap is judged worth a little accuracy; that is a decision for a
person, not the code. Part of the gap reflects the data: younger employees leave far more
often here (28% against 13% for 50+), so they are flagged more readily.

## What real use would additionally require
Legal and ethics review, a defined intervention that only helps people, consultation,
monitoring over time, and a way to contest outputs.
