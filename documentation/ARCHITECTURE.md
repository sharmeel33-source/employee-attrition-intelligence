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

- The core package has no Streamlit dependency except `ui.py` (stylesheet, navigation, charts)
  and `people.py` (the dot chart, drawn on a canvas in the browser). Colours and fonts are in
  `.streamlit/config.toml`; the fonts are served from `static/`.
- The bundle holds both feature-set variants. It is rebuilt if absent or if the
  scikit-learn or NumPy version differs, and is not committed to Git.
- Uploaded files live in Streamlit session state only. They feed the Overview, Workforce
  and Data Management pages; they never train or replace a model.

## The REAL quit-rate model
`fedquits/build.py` downloads OPM files and sums them into `data/opm/cells.parquet`.
`fedquits/fit.py` fits and scores the models in `fedquits/model.py` and saves the results. The
app reads only those saved results (`fedquits/shared.py`), in `views/quit_rates.py` and
`views/quit_check.py`. `fedquits` and `attrition` never import each other, except that the two
REAL pages borrow chart styling from `attrition.ui`; a test checks this.
