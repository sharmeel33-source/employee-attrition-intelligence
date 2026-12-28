import plotly.graph_objects as go
import streamlit as st

from attrition import config, data, fairness, reports, ui

ui.header("Fairness & Responsible AI", "Does the model behave differently between groups?")
key, variant = ui.variant_picker()
training = ui.bundled_data()
bundle = ui.bundle()
y = data.target_vector(training)

st.write("Every record is scored by a copy of the selected model that did not train on it "
         "(5-fold out-of-fold), so groups are as large as the data allows.")
attribute = st.selectbox("Group by", fairness.ATTRIBUTES)
table = fairness.audit(training, y, variant["oof_probability"], variant["threshold"], attribute)

figure = go.Figure()
for colour, metric, low, high, label in [
        (ui.BLUE, "true_positive_rate", "tpr_low", "tpr_high", "True positive rate"),
        (ui.TEAL, "false_positive_rate", "fpr_low", "fpr_high", "False positive rate")]:
    figure.add_bar(x=table["group"], y=table[metric], name=label, marker_color=colour,
                   error_y={"type": "data", "symmetric": False,
                            "array": table[high] - table[metric],
                            "arrayminus": table[metric] - table[low]})
figure.update_layout(title=f"Error rates by {attribute} (95% intervals)", barmode="group",
                     bargap=0.3, yaxis_tickformat=".0%")
ui.show(figure, height=400)
st.dataframe(table.round(3), hide_index=True)

counts = ", ".join(f"{r.group}: {r.n} records, {r.leavers} leavers" for r in table.itertuples())
st.caption(f"Sample sizes. {counts}.")
small = table.loc[~table["reliable"], "group"].tolist()
if small:
    st.warning(f"Too few records to judge (under {fairness.MIN_GROUP} records or "
               f"{fairness.MIN_POSITIVES} leavers): {', '.join(small)}.")
st.write("**Largest gaps between adequately sized groups**")
columns = st.columns(4)
for column, (name, value) in zip(columns, fairness.gaps(table).items()):
    column.metric(name.replace("_", " ").title(), "n/a" if value != value else f"{value:.0%}")

interval = fairness.gap_interval(table)
if interval:
    st.write(f"**Gap in detected leavers: {interval['gap']:.0%}** ({interval['high']} against "
             f"{interval['low']}), 95% interval {interval['lower']:.0%} to {interval['upper']:.0%}. "
             "The pair was picked for being the most different, so the true gap is probably "
             "somewhat smaller than the upper end suggests.")

st.subheader("How the threshold changes the gap")
compare = []
for label, cut in [("Previous rule (highest F1)", variant["f1_threshold"]),
                   ("Current rule (highest F2)", variant["threshold"])]:
    result = fairness.audit(training, y, variant["oof_probability"], cut, attribute)
    found = fairness.gaps(result)
    predicted = variant["oof_probability"] >= cut
    compare.append({"rule": label, "threshold": round(cut, 3),
                    "leavers found": f"{(predicted & (y == 1)).sum()} of {int((y == 1).sum())}",
                    "false alarms": int((predicted & (y == 0)).sum()),
                    "gap in detected leavers": f"{found['true_positive_rate']:.0%}",
                    "gap in false alarms": f"{found['false_positive_rate']:.0%}"})
st.dataframe(compare, hide_index=True)
st.caption("One threshold is used for everyone. It is never set separately by age or any other "
           "group.")
st.markdown("**What was tried to narrow the age gap** (training data only; full tables in "
            "`documentation/EXPERIMENTS.md`): age is not a model input, yet the other features "
            "explain about half of its variation, mostly total working years, job level, income "
            "and job role. Dropping those narrowed the gap but lost much accuracy. Reweighing "
            "the training rows narrowed it slightly. Neither met the limits set in advance, so "
            "**the gap remains**.")

st.subheader("Bias considerations and limitations")
st.markdown(f"""
- Removing {', '.join(config.SENSITIVE_FEATURES)} does **not** make a model fair. Other
  variables act as proxies: total working years tracks age, for example. Compare both
  feature sets in the sidebar.
- Groups with different underlying leaving rates will usually differ in error rates; no
  single threshold equalises every measure.
- The data is fictional, so these gaps say nothing about real populations. The audit shows
  the **method** that real data would require, with legal and ethics review.

### Human oversight
This is a workforce research and planning aid. It must not rank employees, recommend
dismissal or promotion, label anyone as disloyal, or be the basis of any individual
decision. A person accountable for the outcome must review any use of it.
""")
ui.downloads(reports.fairness_report(training, bundle, key), "fairness_audit", "Fairness audit")
