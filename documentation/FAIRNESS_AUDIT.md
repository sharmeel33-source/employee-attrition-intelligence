# Fairness audit

Fictional data: this demonstrates a method and says nothing about real groups.
Out-of-fold predictions for all 1,470 records, default model, threshold 0.154.
TPR is the share of leavers detected; FPR is the share of stayers wrongly flagged.

| Group | n | Leavers | Flagged | TPR (95% interval) | FPR | Precision |
|---|---|---|---|---|---|---|
| Female | 588 | 87 | 31.6% | 82.8% (73.5-89.3) | 22.8% | 38.7% |
| Male | 882 | 150 | 29.9% | 72.7% (65.0-79.2) | 21.2% | 41.3% |
| Under 30 | 326 | 91 | 46.3% | 86.8% (78.4-92.3) | 30.6% | 52.3% |
| 30-39 | 622 | 89 | 28.0% | 75.3% (65.4-83.1) | 20.1% | 38.5% |
| 40-49 | 349 | 34 | 24.9% | 70.6% (53.8-83.2) | 20.0% | 27.6% |
| 50+ | 173 | 23 | 22.0% | 47.8% (29.2-67.0) | 18.0% | 28.9% |
| Human Resources | 63 | 12 | 36.5% | 83.3% (55.2-95.3) | 25.5% | 43.5% |
| Research & Development | 961 | 133 | 26.8% | 72.2% (64.0-79.1) | 19.6% | 37.2% |
| Sales | 446 | 92 | 37.9% | 81.5% (72.4-88.1) | 26.6% | 44.4% |
| Job level 1 | 543 | 143 | 49.0% | 88.1% (81.8-92.4) | 35.0% | 47.4% |
| Job level 2 | 534 | 52 | 23.4% | 71.2% (57.7-81.7) | 18.3% | 29.6% |
| Job level 3 | 218 | 32 | 14.2% | 37.5% (22.9-54.7) | 10.2% | 38.7% |
| Job level 4* | 106 | 5 | 17.0% | 80.0% (37.6-96.4) | 13.9% | 22.2% |
| Job level 5* | 69 | 5 | 14.5% | 40.0% (11.8-76.9) | 12.5% | 20.0% |

\* too few leavers (under 10) to judge.

## Findings
- **Age:** detection falls from 87% (under 30) to 48% (50+), a gap of **39 points** (95%
  interval about 18 to 58), even though Age is not a model input. The 50+ figure rests on 23
  leavers, so the size of the gap is uncertain; its direction is consistent.
- **The gap grew from 31 points** when the threshold was lowered to find more leavers. The
  false-alarm gap grew from 4 to 13 points.
- **Job level:** level 3 detection (38%) is far below level 1 (88%), a gap of 51 points.
- **Gender:** 10 points in detection; the interval includes zero.
- **Including the sensitive attributes** does not help: the age gap becomes 44 points.
- **On the test set alone** only "under 30" and "30-39" have 10 or more leavers (17 and 14;
  40-49 and 50+ have 8 each), so the age gap cannot be judged from the test set.

## Proxies for age and attempts to reduce the gap
All other features together explain about half of the variation in age; total working years
alone explains 48%, job level 27%, monthly income 26%, job role 19%.

Tried on training data only, with limits set in advance (cut the gap by 5 points or more,
lose no more than 0.02 PR-AUC). Cross-validated figures:

| Option | Age gap | PR-AUC | Verdict |
|---|---|---|---|
| Model as used | 39 points | 0.648 | |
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
