import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from attrition import config, data, explain, train, ui

LABELS = {
    "Education": "Education (1 below college ... 5 doctor)",
    "JobSatisfaction": "Job satisfaction (1-4)",
    "EnvironmentSatisfaction": "Environment satisfaction (1-4)",
    "RelationshipSatisfaction": "Relationship satisfaction (1-4)",
    "JobInvolvement": "Job involvement (1-4)", "WorkLifeBalance": "Work-life balance (1-4)",
}

ui.header("Attrition Prediction", "Explore how the model responds to a hypothetical profile.")
key, variant = ui.variant_picker()
st.info("This estimates a pattern learned from fictional data. It cannot tell whether any "
        "person will leave, and must not be used to make decisions about individuals.")

training = ui.bundled_data()
features = variant["features"]
typical = explain.reference_profile(variant)

with st.form("profile"):
    values = {}
    columns = st.columns(3)
    for index, name in enumerate(sorted(features)):
        with columns[index % 3]:
            if name in config.CATEGORIES:
                options = config.CATEGORIES[name]
                values[name] = st.selectbox(name, options, index=options.index(typical[name]))
            else:
                low, high = int(training[name].min()), int(training[name].max())
                values[name] = st.number_input(LABELS.get(name, name), low, high,
                                               int(round(typical[name])))
    submitted = st.form_submit_button("Estimate", type="primary")

if submitted:
    profile = pd.DataFrame([values])
    probability = float(train.predict_probability(variant, profile)[0])
    st.session_state["last_prediction"] = (key, values, probability)

stored = st.session_state.get("last_prediction")
if stored and stored[0] == key:
    _, values, probability = stored
    profile = pd.DataFrame([values])
    threshold = variant["threshold"]
    columns = st.columns(2)
    columns[0].metric("Estimated model probability", f"{probability:.0%}")
    columns[1].metric(f"Classification at threshold {threshold:.2f}",
                      "Above threshold" if probability >= threshold else "Below threshold")
    for name, count in data.consistency_checks(profile).items():
        if count:
            st.warning(f"Unrealistic combination: {name}. The estimate is unreliable.")

    explanation = explain.explain(variant, profile)
    effects = explanation.values.iloc[0]
    top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(10)[::-1]
    figure = go.Figure(go.Bar(
        x=top.values, y=top.index, orientation="h",
        marker_color=[ui.RED if v > 0 else ui.BLUE for v in top.values],
        text=["raises" if v > 0 else "lowers" for v in top.values], textposition="auto",
        hovertemplate="%{y}: %{x:+.3f}<extra></extra>"))
    figure.update_layout(title="Largest contributions to this estimate",
                         xaxis_title=f"Contribution ({explanation.units})")
    ui.show(figure, legend=False, height=420)
    st.caption(f"Method: {explanation.method}. Red raises the estimate and blue lowers it, "
               "relative to the model's average. These describe the model's arithmetic, not "
               "why anyone would leave.")
    st.markdown("**Limitations:** trained on 1,176 fictional records; no information about "
                "personal circumstances, labour market or events over time; uncertainty on "
                "any single estimate is large.")
