import plotly.graph_objects as go
import streamlit as st

from attrition import config, data, fairness, labels, reports, ui

key, variant = ui.current_variant()
training = ui.bundled_data()
bundle = ui.bundle()
y = data.target_vector(training)
top = st.container()

attribute = st.selectbox("Group by", fairness.ATTRIBUTES, index=1)
table = fairness.audit(training, y, variant["oof_probability"], variant["threshold"], attribute)
interval = fairness.gap_interval(table)

figure = go.Figure()
for colour, shape, metric, low, high, label in [
        (ui.APRICOT, "", "true_positive_rate", "tpr_low", "tpr_high",
         "Leavers found (true positive rate)"),
        (ui.ROSE, "/", "false_positive_rate", "fpr_low", "fpr_high",
         "Stayers flagged (false positive rate)")]:
    figure.add_bar(x=table["group"], y=table[metric], name=label, marker_color=colour,
                   marker_pattern_shape=shape,
                   error_y={"type": "data", "symmetric": False, "color": ui.INK,
                            "array": table[high] - table[metric],
                            "arrayminus": table[metric] - table[low]})
figure.update_layout(title=f"Error rates by {attribute} (95% intervals)", barmode="group",
                     bargap=0.3, yaxis_tickformat=".0%")
if attribute == "Age group":  # youngest first, not alphabetical
    figure.update_xaxes(categoryorder="array", categoryarray=["Under 30", "30-39", "40-49", "50+"])
with top:
    if interval:
        finding = (f"The model finds <em>fewer leavers in {interval['low']}</em> than in "
                   f"{interval['high']}: a gap of {100 * interval['gap']:.0f} percentage points.")
    else:
        finding = "No two groups are large enough to compare fairly here."
    ui.header("Fairness & Responsible AI", finding,
              f"Error rates by {attribute}. Whiskers show 95% intervals. Change the grouping below.")
    ui.show(figure, height=440)
with st.container(key="switch"):
    ui.mode_switch()
ui.model_controls(switch=False)
st.dataframe(labels.table(table.round(3)), hide_index=True)
st.caption("Every record is scored by a copy of the selected model that did not train on it "
           "(5-fold out-of-fold), so groups are as large as the data allows.")

counts = ", ".join(f"{r.group}: {r.n} records, {r.leavers} leavers" for r in table.itertuples())
st.caption(f"Sample sizes. {counts}.")
small = table.loc[~table["reliable"], "group"].tolist()
if small:
    st.warning(f"Too few records to judge (under {fairness.MIN_GROUP} records or "
               f"{fairness.MIN_POSITIVES} leavers): {', '.join(small)}.")
st.write("**Largest gaps between adequately sized groups, in percentage points**")
columns = st.columns(4)
for column, (name, value) in zip(columns, fairness.gaps(table).items()):
    column.metric(labels.label(name), "n/a" if value != value else f"{100 * value:.0f} points")

interval = fairness.gap_interval(table)
if interval:
    st.write(f"**Gap in detected leavers: {100 * interval['gap']:.0f} percentage points** "
             f"({interval['high']} against {interval['low']}), 95% interval "
             f"{100 * interval['lower']:.0f} to {100 * interval['upper']:.0f} points. "
             "The pair was picked for being the most different, so the true gap is probably "
             "somewhat smaller than the upper end suggests.")

st.subheader("Standard threshold or find more leavers?")
compare = fairness.mode_comparison(training, variant, y, attribute)
st.dataframe(fairness.in_points(compare), hide_index=True)
st.caption("Standard is the default. That is a fairness decision, not a better score: finding "
           "more leavers is possible, but it adds false alarms and widens the age gap. One "
           "threshold is used for everyone; it is never set separately by age or any group.")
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
  feature sets above.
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
