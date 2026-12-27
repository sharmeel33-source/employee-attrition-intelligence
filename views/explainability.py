import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from attrition import data, explain, train, ui
from attrition.features import RatioFeatures

ui.header("Explainable AI", "What the selected model relies on.")
key, variant = ui.variant_picker()
st.warning("Feature importance is not causation. A variable can matter to the model because "
           "it is correlated with something else, and changing it in real life may change "
           "nothing.", icon="⚠️")

training = ui.bundled_data()
_, test = train.split(training)
# Same rows including the ratio columns the model computes, so their values can be shown.
shown = RatioFeatures().fit(test).transform(test)


@st.cache_data(show_spinner="Computing explanations...")
def explanations(variant_key: str):
    chosen = ui.bundle()["variants"][variant_key]
    result = explain.explain(chosen, test)
    shuffled = explain.permutation_table(chosen, test, data.target_vector(test).to_numpy())
    return result, shuffled


result, shuffled = explanations(key)
st.write(f"**Model:** {variant['selected']} · **Method:** {result.method} · "
         f"**Units:** {result.units} · computed on the {len(test)} test records.")

importance = explain.global_importance(result).head(15)
left, right = st.columns(2)
with left:
    figure = px.bar(importance[::-1], x="mean_abs_impact", y="variable", orientation="h",
                    title="Global importance (mean absolute impact)",
                    labels={"mean_abs_impact": f"Mean |impact| ({result.units})", "variable": ""})
    ui.show(figure, legend=False, height=480)
with right:
    top = shuffled.head(15)[::-1]
    figure = go.Figure(go.Bar(x=top["pr_auc_drop"], y=top["variable"], orientation="h",
                              marker_color=ui.TEAL, error_x={"type": "data", "array": top["std"]}))
    figure.update_layout(title="Permutation importance (PR-AUC drop)")
    ui.show(figure, legend=False, height=480)

st.subheader("Summary: direction and size of each variable's impact")
names = importance["variable"].head(10).tolist()
rng = np.random.default_rng(42)
figure = go.Figure()
for position, name in enumerate(names[::-1]):
    values = shown[name]
    if values.dtype == object:
        shade = values.astype("category").cat.codes.to_numpy(float)
    else:
        shade = values.rank(pct=True).to_numpy()
    shade = shade / max(shade.max(), 1)
    figure.add_scatter(
        x=result.values[name], y=position + rng.uniform(-0.28, 0.28, len(test)), mode="markers",
        marker={"size": 5, "color": shade, "cmin": 0, "cmax": 1,
                "colorscale": [[0, "#1f4f8f"], [1, "#b7d3f6"]], "showscale": position == 0,
                "colorbar": {"title": "value", "tickvals": [0, 1], "ticktext": ["low", "high"]}},
        customdata=values.astype(str), hovertemplate=f"{name}=%{{customdata}}<br>%{{x:+.3f}}<extra></extra>")
figure.update_yaxes(tickvals=list(range(len(names))), ticktext=names[::-1])
figure.update_layout(xaxis_title=f"Impact on output ({result.units})")
ui.show(figure, legend=False, height=520)
st.caption("For text categories the shade only separates categories; hover for the value.")

st.subheader("Individual explanation (test record)")
row = st.number_input("Test record number", 1, len(test), 1) - 1
record = test.iloc[[row]]
probability = float(train.predict_probability(variant, record)[0])
st.write(f"Estimated model probability: **{probability:.0%}**")
effects = result.values.iloc[row]
top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(10)
st.dataframe({"variable": top.index, "value": [str(shown.iloc[row][n]) for n in top.index],
              f"impact ({result.units})": top.round(3).to_numpy()}, hide_index=True)
