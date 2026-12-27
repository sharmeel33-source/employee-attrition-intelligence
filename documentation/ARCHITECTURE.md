# Architecture

```
data/raw CSV ──> data.py (load, validate, quality)
                    │
                    v
features.py  RatioFeatures -> impute -> scale / one-hot      (a scikit-learn Pipeline)
                    │
                    v
train.py     split -> grid search CV -> select -> threshold -> bundle (models/, joblib)
                    │
        ┌───────────┼──────────────┐
        v           v              v
  evaluate.py   explain.py    fairness.py
        └───────────┼──────────────┘
                    v
              reports.py (CSV, Excel, PDF)
                    │
          app.py + views/ (Streamlit)
```

- The core package has no Streamlit dependency except `ui.py`.
- The bundle holds both feature-set variants. It is rebuilt if absent or if the
  scikit-learn or NumPy version differs, and is not committed to Git.
- Uploaded files live in Streamlit session state only. They feed the Overview, Workforce
  and Data Management pages; they never train or replace a model.
