# Fairness audit

Fictional data: this demonstrates a method and says nothing about real groups.
Out-of-fold predictions for all 1,470 records, default model, threshold 0.359.

| Group | n | Leavers | Flagged | TPR | FPR | Precision |
|---|---|---|---|---|---|---|
| Female | 588 | 87 | 15.0% | 58.6% | 7.4% | 58.0% |
| Male | 882 | 150 | 14.3% | 52.0% | 6.6% | 61.9% |
| Under 30 | 326 | 91 | 23.9% | 61.5% | 9.4% | 71.8% |
| 30-39 | 622 | 89 | 12.7% | 56.2% | 5.4% | 63.3% |
| 40-49 | 349 | 34 | 12.0% | 47.1% | 8.3% | 38.1% |
| 50+ | 173 | 23 | 8.7% | 30.4% | 5.3% | 46.7% |
| Human Resources | 63 | 12 | 17.5% | 66.7% | 5.9% | 72.7% |
| Research & Development | 961 | 133 | 12.0% | 48.9% | 6.0% | 56.5% |
| Sales | 446 | 92 | 19.7% | 60.9% | 9.0% | 63.6% |
| Job level 1 | 543 | 143 | 24.1% | 62.9% | 10.2% | 68.7% |
| Job level 2 | 534 | 52 | 12.0% | 55.8% | 7.3% | 45.3% |
| Job level 3 | 218 | 32 | 5.5% | 25.0% | 2.2% | 66.7% |
| Job level 4* | 106 | 5 | 5.7% | 40.0% | 4.0% | 33.3% |
| Job level 5* | 69 | 5 | 1.4% | 0.0% | 1.6% | 0.0% |

\* too few leavers to interpret.

## Findings
- **Age:** true positive rate falls from 61.5% (under 30) to 30.4% (50+), a gap of 31
  points, **even though Age is excluded**. Other variables carry age information. The 50+
  figure rests on 23 leavers, so its interval is wide.
- **Job level:** level 3 has a much lower true positive rate (25%) than level 1 (63%).
- **Gender:** gaps are small (TPR 7 points, FPR 1 point), within overlapping intervals.
- **Excluding vs including sensitive attributes:** including them narrows the gender TPR
  gap (7 to 2 points) but widens the age TPR gap (31 to 40 points). Neither choice makes
  the model fair.

## What real use would additionally require
Legal and ethics review, a defined intervention that only helps people, consultation,
monitoring over time, and a way to contest outputs.
