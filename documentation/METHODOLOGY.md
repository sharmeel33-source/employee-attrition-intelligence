# Methodology

1. **Split:** 80/20, stratified on the target, seed 42 (1,176 / 294).
2. **Pipeline:** engineered ratios, averages and flags; median or most-frequent imputation,
   standard scaling, one-hot encoding. Every fitted step is inside the pipeline, so
   cross-validation refits it on each fold's training part.
3. **Models:** majority baseline, logistic regression, decision tree, random forest,
   gradient boosting. Grid search with stratified 5-fold CV on the training split.
4. **Selection:** highest mean CV PR-AUC. PR-AUC suits a 16% positive class better than
   accuracy.
5. **No class weighting or resampling:** balanced weights were tried and lowered PR-AUC
   (EXPERIMENTS.md). Imbalance is handled by the threshold.
6. **Threshold:** default maximises F1 on out-of-fold training predictions. A "find more
   leavers" option maximises F2 (recall counted twice). F1 is the default to limit false
   alarms and the age gap, which is a fairness choice rather than a better score.
7. **Test set:** never used to choose anything. It was also scored for the first version, so
   it is no longer a completely unseen sample for comparing the two. The app's threshold
   slider lets users explore test trade-offs; that does not change the recorded threshold.
8. **Explanations:** SHAP (linear explainer for logistic regression, tree explainer
   otherwise), one-hot columns summed per source variable. Permutation importance as a
   second view. A one-variable replacement method is used if SHAP cannot be imported.
9. **Fairness:** 5-fold out-of-fold predictions for all 1,470 rows with the selected
   settings. Because settings were tuned on 80% of those rows, figures are slightly
   optimistic.

## Cross-validation results (training split, default feature set)
| Model | PR-AUC (mean ± sd) | ROC-AUC |
|---|---|---|
| Logistic Regression | 0.681 ± 0.056 | 0.852 |
| Gradient Boosting | 0.595 ± 0.027 | 0.813 |
| Random Forest | 0.575 ± 0.049 | 0.808 |
| Decision Tree | 0.375 ± 0.056 | 0.744 |
| Majority baseline | 0.162 ± 0.000 | 0.500 |

These come from the single seeded 5-fold split used for tuning. EXPERIMENTS.md averages five
repeats and gives a lower, steadier 0.648. With all attributes, logistic regression reaches
CV PR-AUC 0.688 and test ROC-AUC 0.834.

XGBoost was not added: a linear model already beats the tree ensembles here.
