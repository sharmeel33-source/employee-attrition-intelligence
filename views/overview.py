import html

import streamlit as st

from attrition import config, data, fairness, people, reports, ui

frame, source = ui.active_data()
has_target = config.TARGET in frame.columns

if has_target:
    leavers = int(data.target_vector(frame).sum())
    finding = (f"<em>{leavers:,} of {len(frame):,}</em> records left, about "
               f"{leavers / len(frame):.0%}.")
    overtime = data.attrition_by(frame, "OverTime").set_index("OverTime")["rate"]
    if {"Yes", "No"} <= set(overtime.index):
        finding += (f" Among people who work overtime it is <em>{overtime['Yes']:.0%}</em>, "
                    f"against {overtime['No']:.0%} for those who do not.")
else:
    finding = f"<em>{len(frame):,} records</em>, with no column saying who left."
ui.header("Executive Overview", finding, f"Data source: {html.escape(source)}. "
          "Press a button to regroup the same people.")
people.field(frame)

columns = st.columns([1, 1, 1, 1])
columns[0].metric("Employee records", f"{len(frame):,}")
if has_target:
    columns[1].metric("Recorded leavers", f"{leavers:,}")
    columns[2].metric("Historical attrition", f"{leavers / len(frame):.1%}")
columns[3].metric("Median tenure (years)", f"{frame['YearsAtCompany'].median():.0f}")

if has_target:
    left, right = st.columns([2, 3])
    with left:
        ui.show(ui.rate_bar(frame, "Department"), height=280, legend=False)
        ui.show(ui.rate_bar(frame, "OverTime"), height=220, legend=False)
    with right:
        ui.show(ui.rate_bar(frame, "JobRole"), height=516, legend=False)
    st.caption("Differences between groups are associations in this data, not causes.")
else:
    st.info("This file has no Attrition column, so historical rates cannot be shown.")

st.subheader("What the model can find")
ui.model_controls()
key, variant = ui.current_variant()
info = variant["models"][variant["selected"]]
st.markdown(f"**{variant['selected']}**, chosen by cross-validated PR-AUC on the training split "
            f"of the bundled data. Feature set: {config.VARIANTS[key].lower()}.")
columns = st.columns([3, 3, 2, 2])
columns[0].metric("Test recall", f"{info['test']['recall']:.0%}")
columns[1].metric("Test precision", f"{info['test']['precision']:.0%}")
columns[2].metric("Test ROC-AUC", f"{info['test']['roc_auc']:.3f}")
columns[3].metric("Test PR-AUC", f"{info['test']['pr_auc']:.3f}")
test = info["test"]
st.caption(f"Held-out test set of {variant['n_test']} records at threshold "
           f"{variant['threshold']:.2f}: {test['tp']} leavers found, {test['fn']} missed, "
           f"{test['fp']} people flagged who stayed.")
y_all = data.target_vector(ui.bundled_data())
st.markdown("**The two thresholds** (age gap measured over all records)")
st.dataframe(fairness.mode_comparison(ui.bundled_data(), variant, y_all, "Age group").style.format(
    {"gap in detected leavers": "{:.0%}", "gap in false alarms": "{:.0%}"}), hide_index=True)
st.caption("Standard is the default because it causes fewer false alarms and a smaller age gap, "
           "not because it scores better: it misses more leavers.")

st.subheader("Workforce analytics summary")
ui.downloads(reports.workforce_summary(frame), "workforce_summary", "Workforce analytics summary")
