import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from attrition import ui
from fedquits import config, model, shared

result = shared.results()
chosen, base = result["chosen"]["model"], result["chosen"]["baseline"]
test, groups = result["test"], result["groups"]
ours, theirs = test.loc[chosen, "rate error"], test.loc[base, "rate error"]
low, high = result["difference"]
test_name = config.NAMES[config.TEST_PERIOD]

if result["beats_baseline"]:
    verdict, note = "<em>beats the simple baseline</em>", ""
elif ours < theirs:
    verdict, note = ("<em>does not clearly beat the simple baseline</em>",
                     " The gap is small enough to be chance.")
else:
    verdict, note = "<em>does not beat the simple baseline</em>", ""
ui.header("REAL data · Can the model be trusted?",
          f"The model {verdict}: it misses by <em>{ours:.2f}</em> quits per 100, the baseline by "
          f"{theirs:.2f}.",
          f"{model.MODELS[chosen]}, tested once on {test_name}, on {len(groups):,} groups of "
          f"{config.MIN_GROUP} or more employees.{note}")

figure = go.Figure()
top = 0.0
for method, colour, symbol, label in [(chosen, ui.APRICOT, "circle", model.MODELS[chosen]),
                                      (base, ui.LAVENDER, "diamond-open", "Baseline")]:
    bands = model.calibration(groups, method)
    top = max(top, bands["predicted"].max(), bands["actual"].max())
    figure.add_scatter(x=bands["predicted"], y=bands["actual"], mode="markers+lines", name=label,
                       marker={"color": colour, "size": 11, "symbol": symbol, "line": {"width": 2}},
                       line={"color": colour, "dash": "solid" if method == chosen else "dot"},
                       hovertemplate="predicted %{x:.2f}, actual %{y:.2f}<extra></extra>")
figure.add_scatter(x=[0, top * 1.05], y=[0, top * 1.05], mode="lines", name="Perfect",
                   line={"color": ui.MUTED, "dash": "dash"}, hoverinfo="skip")
figure.update_layout(title="Calibration: predicted and actual",
                     xaxis={"title": "Predicted quits per 100", "rangemode": "tozero"},
                     yaxis={"title": "Actual per 100", "rangemode": "tozero"})
ui.show(figure, height=440)
ratio = test.loc[chosen, "predicted / actual quits"]
st.caption(f"Each mark is a tenth of employees, ordered by predicted rate. Overall the model "
           f"predicted {ratio:.2f} times as many quits as happened.")


def table(scores: pd.DataFrame) -> pd.DataFrame:
    view = pd.DataFrame({
        "Method": [model.LABELS[m] for m in scores.index],
        "Rate error (per 100)": scores["rate error"].round(3),
        "Poisson deviance": scores["deviance"].round(3),
        "Predicted / actual quits": scores["predicted / actual quits"].round(2),
        "Rank correlation": scores["rank correlation"].round(3),
        "Quits in highest tenth": scores["quits in top tenth"].map("{:.1%}".format),
    })
    return view


st.subheader(f"Test period: {test_name}")
st.dataframe(table(test), hide_index=True, width="stretch")
st.caption(f"Model minus baseline rate error: {ours - theirs:+.3f} per 100 (95% range "
           f"{low:+.3f} to {high:+.3f}, resampling agencies). Lower error and deviance are better. "
           "Ranking: rank correlation is 1 for a perfect order; the last column is the share of "
           "all quits in the tenth of employees ranked highest (10% would be no better than chance).")

st.subheader("How the choice was made")
mean = result["validation"].drop(columns="period").groupby("method", sort=False).mean()
st.dataframe(table(mean.loc[list(model.LABELS)]), hide_index=True, width="stretch")
periods = ", ".join(config.NAMES[p] for p in config.VALIDATION_PERIODS)
st.caption(f"Averages over {periods}, each predicted from earlier periods only. The baseline and "
           "the model with the lowest deviance here were chosen, before the test period was scored.")

st.subheader("What this cannot tell you")
st.markdown(f"""
- It describes **groups**. It says nothing about whether any person will quit.
- A difference between groups is **not a cause**.
- Each prediction uses the group's size at the start of the period and earlier periods only. It
  cannot foresee a new policy, hiring freeze or buy-out.
- A record filed more than {config.LAG_MONTHS} months after a period ends is not counted, and OPM
  revises its files.
- Groups under {config.MIN_GROUP} employees are neither shown nor scored.
- People hired and lost within a period count as quits but may be missing from the headcount, so
  rates for under one year of service run high.
""")
