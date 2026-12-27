# Testing

Run `python -m pytest` after installing `requirements-dev.txt`.

## Last results (2026-12-28, Windows 10, Python 3.10.0)
| Check | Result |
|---|---|
| Test suite in a fresh clone and new virtual environment | 52 passed, 0 failed |
| `pip check` | no broken requirements |
| App launched from that clone, no saved model | health 200; trained and rendered |
| Every page in Microsoft Edge (headless) | no exceptions, no browser errors |
| Prediction form, CSV upload, 18 downloads (CSV/Excel/PDF) in Edge | all succeeded |

## Coverage
Loading and schema; unreadable, oversized and invalid files; leakage; reproducibility;
all models; probability ranges; persistence; metrics and fairness against hand
calculations; SHAP additivity; fallback explanations; exports and formula injection;
every Streamlit page. Tests train with small grids; the full search is `scripts/train.py`.

## Not tested
Streamlit Community Cloud, macOS, Linux, mobile layouts, concurrent users, and how the PDF
and Excel files look in desktop readers (they are opened programmatically only).
