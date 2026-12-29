import plotly.graph_objects as go
import streamlit as st

from attrition import config, evaluate, labels, reports, train, ui

key, variant = ui.current_variant()
bundle = ui.bundle()
table = train.comparison_table(variant)
found = variant["models"][variant["selected"]]["test"]
ui.header("ML Laboratory",
          f"On records it never saw, the model finds <em>{found['tp']} of "
          f"{found['tp'] + found['fn']}</em> leavers and wrongly flags {found['fp']} people who stayed.",
          "Model comparison on the bundled fictional data. Uploads never retrain models.")
names = list(variant["models"])
y_test = variant["y_test"]
curve_tabs = st.tabs(["Precision-recall curves", "ROC curves"])
for column, kind, x, y, title in [(curve_tabs[0], "pr", "recall", "precision", "Precision-recall curves"),
                                  (curve_tabs[1], "roc", "fpr", "tpr", "ROC curves")]:
    figure = go.Figure()
    for colour, dash, name in zip(ui.SERIES, ["solid", "dot", "dash", "dashdot", "longdash"],
                                  [n for n in names if not n.startswith("Dummy")] + names[:1]):
        curve = evaluate.curves(y_test, variant["models"][name]["test_probability"])[kind]
        if kind == "pr" and name.startswith("Dummy"):
            # A no-skill classifier sits at the share of leavers, at every recall.
            curve = {"recall": [0, 1], "precision": [y_test.mean()] * 2}
        figure.add_scatter(x=curve[x], y=curve[y], name=name, mode="lines",
                           line={"color": colour, "dash": dash, "width": 2.5})
    figure.update_layout(title=title, xaxis_title="False positive rate" if x == "fpr" else "Recall",
                         yaxis_title="True positive rate" if y == "tpr" else "Precision")
    with column:
        ui.show(figure, height=480)

ui.model_controls()
st.markdown(f"**Selected:** {variant['selected']}, by highest mean cross-validated PR-AUC on "
            f"{variant['n_train']} training records. The {variant['n_test']} test records played "
            "no part in choosing the model, its settings or its threshold.")
st.subheader("Cross-validation (training split)")
st.dataframe(labels.table(table[["model", "selected", "cv_pr_auc", "cv_pr_auc_std", "cv_roc_auc",
                                 "cv_f1", "cv_precision", "cv_recall", "cv_accuracy"]].round(3)),
             hide_index=True)
st.caption("Cross-validation F1, precision, recall and accuracy use a 0.5 threshold.")

st.subheader("Missed leavers against false alarms")
st.dataframe(labels.table(variant["tradeoff"].round(3)), hide_index=True)
st.caption(f"Selected model on the training split (out-of-fold). The app is currently using "
           f"{variant['threshold']:.2f} ({train.MODES[variant['mode']]}). Which mistake matters "
           "more is a judgement, not a fact: with real data, set the threshold from the cost of "
           "each.")

st.subheader("Held-out test split")
st.dataframe(labels.table(table[["model", "test_threshold", "test_accuracy", "test_precision",
                                 "test_recall", "test_f1", "test_roc_auc", "test_pr_auc",
                                 "test_brier"]].round(3)), hide_index=True)
st.caption("The baseline shows why accuracy alone misleads: it finds no leavers at all, "
           "yet is right about 84% of the time.")

st.subheader("Inspect one model")
name = st.selectbox("Model", names, index=names.index(variant["selected"]))
probability = variant["models"][name]["test_probability"]
default = variant["models"][name]["test_threshold"]
threshold = st.slider("Decision threshold", 0.05, 0.95, float(round(default, 2)), 0.01)
metrics = evaluate.metrics_at(y_test, probability, threshold)
columns = st.columns(4)
for column, label in zip(columns, ["precision", "recall", "f1", "accuracy"]):
    column.metric(labels.label(label), f"{metrics[label]:.1%}")
st.info(f"At {threshold:.2f}: **{metrics['fp']} false positives** (flagged but stayed, "
        f"risking unwarranted attention or stigma) and **{metrics['fn']} false negatives** "
        "(left without being flagged, so no support was considered). Lowering the threshold "
        "trades the second error for the first. Moving this slider on test data is for "
        "understanding only; the recorded threshold was set on training data.")

left, right = st.columns(2)
with left:
    matrix = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    heat = go.Figure(go.Heatmap(z=matrix, x=["Predicted stay", "Predicted leave"],
                                y=["Actually stayed", "Actually left"], colorscale=ui.SEQUENTIAL,
                                text=matrix, texttemplate="%{text}", showscale=False,
                                xgap=2, ygap=2))
    heat.update_layout(title="Confusion matrix", yaxis_autorange="reversed")
    ui.show(heat, legend=False)
    report = evaluate.report_table(y_test, probability, threshold).round(3)
    st.dataframe(labels.table(report).rename(index={"accuracy": "Accuracy", "macro avg": "Simple average",
                                                    "weighted avg": "Weighted average"}))
with right:
    calibration = evaluate.calibration_table(y_test, probability)
    figure = go.Figure()
    figure.add_scatter(x=[0, 1], y=[0, 1], name="Perfect", mode="lines",
                       line={"dash": "dash", "color": ui.MUTED, "width": 2})
    figure.add_scatter(x=calibration["predicted"], y=calibration["observed"], name=name,
                       mode="lines+markers", line={"color": ui.APRICOT, "width": 3},
                       marker={"size": 9}, customdata=calibration["count"],
                       hovertemplate="predicted %{x:.0%}, observed %{y:.0%}, n=%{customdata}<extra></extra>")
    figure.update_layout(title="Calibration (test split)", xaxis_title="Mean predicted",
                         yaxis_title="Observed leaving rate")
    ui.show(figure)

sweep = evaluate.threshold_table(y_test, probability)
figure = go.Figure()
for colour, dash, metric in zip(ui.SERIES, ["solid", "dot", "dash"], ["precision", "recall", "f1"]):
    figure.add_scatter(x=sweep["threshold"], y=sweep[metric], name=metric.title(),
                       line={"color": colour, "dash": dash, "width": 2.5})
figure.add_vline(x=threshold, line_color=ui.MUTED, line_dash="dot")
figure.update_layout(title="Threshold analysis (test split)", xaxis_title="Threshold")
ui.show(figure)
with st.expander("Threshold table"):
    st.dataframe(labels.table(sweep.round(3)), hide_index=True)

st.subheader("Model reports")
ui.downloads(reports.model_evaluation(bundle, key), "model_evaluation", "Model evaluation")
st.write("**Model metadata**")
ui.downloads(reports.metadata(bundle, key), "model_metadata", "Model metadata")
