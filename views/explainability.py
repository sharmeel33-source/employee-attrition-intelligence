import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from attrition import data, explain, labels, train, ui
from attrition.features import RatioFeatures

key, variant = ui.current_variant()
top = st.container()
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
names = importance["variable"].tolist()
with top:
    ui.header("Explainable AI",
              f"The model leans most on <em>{labels.inline(names[0])}</em>, then "
              f"{labels.inline(names[1])} and {labels.inline(names[2])}.",
              "That is what moves its estimates. It is not why anyone leaves.")
    figure = px.bar(importance[::-1].assign(variable=lambda t: t["variable"].map(labels.label)),
                    x="mean_abs_impact", y="variable", orientation="h",
                    title="Global importance",
                    labels={"mean_abs_impact": f"Mean |impact| ({result.units})", "variable": ""})
    figure.update_traces(marker_color=ui.LAVENDER)
    ui.show(figure, legend=False, height=500)
st.warning("Feature importance is not causation. A variable can matter to the model because "
           "it is correlated with something else, and changing it in real life may change "
           "nothing.")
ui.model_controls(switch=False)
top15 = shuffled.head(15)[::-1]
figure = go.Figure(go.Bar(x=top15["pr_auc_drop"], y=top15["variable"].map(labels.label), orientation="h",
                          marker_color=ui.MINT,
                          error_x={"type": "data", "array": top15["std"], "color": ui.INK}))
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
                "colorscale": [[0, "#8d6fc7"], [1, "#fff0c4"]], "showscale": position == 0,
                "colorbar": {"title": "value", "tickvals": [0, 1], "ticktext": ["low", "high"]}},
        customdata=values.map(labels.value).astype(str),
        hovertemplate=f"{labels.label(name)}: %{{customdata}}<br>%{{x:+.3f}}<extra></extra>")
figure.update_yaxes(tickvals=list(range(len(names))), ticktext=[labels.label(n) for n in names[::-1]])
figure.update_layout(xaxis_title=f"Impact on output ({result.units})")
with st.container(key="swarm"):
    ui.show(figure, legend=False, height=520)
st.caption("For text categories the shade only separates categories; hover for the value.")

st.subheader("Individual explanation (test record)")
row = st.number_input("Test record number", 1, len(test), 1) - 1
record = test.iloc[[row]]
probability = float(train.predict_probability(variant, record)[0])
st.write(f"Estimated model probability: **{probability:.0%}**")
effects = result.values.iloc[row]
top = effects.reindex(effects.abs().sort_values(ascending=False).index).head(10)
cells = [shown.iloc[row][n] for n in top.index]
st.dataframe({"Variable": [labels.label(n) for n in top.index],
              "Value": [f"{v:.2f}".removesuffix(".00") if isinstance(v, float) else str(labels.value(v))
                        for v in cells],
              f"Impact ({result.units})": top.round(3).to_numpy()}, hide_index=True)
