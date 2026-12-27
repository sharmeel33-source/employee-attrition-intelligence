# Methodology

1. **Split:** 80/20, stratified on the target, seed 42 (1,176 / 294).
2. **Pipeline:** ratio features, median or most-frequent imputation, standard scaling,
   one-hot encoding. Every fitted step is inside the pipeline, so cross-validation refits
   it on each fold's training part.
3. **Models:** majority baseline, logistic regression, decision tree, random forest,
   gradient boosting. Grid search with stratified 5-fold CV on the training split.
4. **Selection:** highest mean CV PR-AUC. PR-AUC suits a 16% positive class better than
   accuracy.
5. **No class weighting or resampling:** both distort predicted probabilities, which the
   app displays. Imbalance is handled by the threshold.
6. **Threshold:** maximises F1 on out-of-fold training predictions.
7. **Test set:** scored once for reporting. The app's threshold slider lets users explore
   test trade-offs; that does not change the recorded threshold.
8. **Explanations:** SHAP (linear explainer for logistic regression, tree explainer
   otherwise), one-hot columns summed per source variable. Permutation importance as a
   second view. A one-variable replacement method is used if SHAP cannot be imported.
9. **Fairness:** 5-fold out-of-fold predictions for all 1,470 rows with the selected
   settings. Because settings were tuned on 80% of those rows, figures are slightly
   optimistic.

## Cross-validation results (training split, default feature set)
| Model | PR-AUC (mean ± sd) | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.648 ± 0.035 | 0.840 |
| Gradient Boosting | 0.601 ± 0.052 | 0.822 |
| Random Forest | 0.558 ± 0.055 | 0.805 |
| Decision Tree | 0.368 ± 0.030 | 0.717 |
| Majority baseline | 0.162 ± 0.000 | 0.500 |

With all attributes, logistic regression reaches CV PR-AUC 0.670 and test ROC-AUC 0.817,
PR-AUC 0.595.

XGBoost was not added: a linear model already beats the tree ensembles here.
