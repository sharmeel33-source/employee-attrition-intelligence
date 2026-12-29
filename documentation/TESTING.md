# Testing

Run `python -m pytest` after installing `requirements-dev.txt`.

## Last results (2026-12-29)
| Check | Result |
|---|---|
| Test suite in a fresh clone and new virtual environment, Windows 10, Python 3.10.0 | 85 passed, 0 failed |
| The same on Linux (Ubuntu), Python 3.12.3 | 85 passed, 0 failed |
| REAL model: target, late records, leakage, small groups, saved results refit | covered by `tests/test_fedquits.py` |
| Two visitors at once in Edge, different uploads: screens, downloads, logs, disk | neither saw the other's data |
| Loading states in screenshots, desktop and phone size | checked |
| `pip check` | no broken requirements |
| Every page in Microsoft Edge (headless) | 1366x850 and 390x844: no exceptions or browser errors, no sideways overflow |
| Automated check of each page: light backgrounds, text contrast under 4.5 to 1 | none found. The check reads CSS colours only (not chart canvases or the dot field); it flags slider value labels, which were checked by eye |
| Prediction form, CSV upload, 15 downloads (CSV/Excel/PDF) in Edge | all succeeded |

On the live app on Streamlit Community Cloud, every navigation button was clicked with a mouse
at its top, middle and bottom, at 1366x768 and 390x844 (a phone-sized browser, not a phone).

## Coverage
Loading and schema; unreadable, oversized and invalid files; leakage; reproducibility;
all models; probability ranges; persistence; metrics, thresholds, fairness and gap
intervals against hand calculations; engineered features are row-wise and use no sensitive
column; SHAP additivity; fallback explanations; exports and formula injection; every
Streamlit page. Tests train with small grids; the full search is `scripts/train.py`.

## Not tested
macOS, real phones, concurrent users, and how the PDF
and Excel files look in desktop readers (they are opened programmatically only).
