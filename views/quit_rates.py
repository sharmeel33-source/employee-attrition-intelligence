import html

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from attrition import ui
from fedquits import config, model, shared

result, meta = shared.results(), shared.meta()
chosen = result["chosen"]["model"]
test_name = config.NAMES[config.TEST_PERIOD]
rows = result["rows"]

overall = 100 * rows["quits"].sum() / rows["employees"].sum()
by_service = model.group_table(rows, ["service"]).set_index("service")
by_service = by_service.drop(index="Not stated", errors="ignore")
rate = 100 * by_service["quits"] / by_service["employees"]
ui.header("REAL data · U.S. federal civilian workforce",
          f"From January to June 2026, <em>{overall:.1f} in every 100</em> federal employees quit. "
          f"Among those with {html.escape(rate.idxmax().lower())} of service it was "
          f"<em>{rate.max():.1f}</em>; with {html.escape(rate.idxmin().lower())}, {rate.min():.1f}.",
          "Voluntary resignations only. Deferred resignations, retirements and other exits are "
          "not counted.")
st.warning("This period may be unusual. 2025 brought a hiring freeze, the Deferred Resignation "
           "Program and large staff reductions, and quitting in 2026 need not follow earlier "
           "patterns. Treat every figure as a description of this period, not a rule.")

field = st.radio("Compare by", list(config.DIMENSIONS), format_func=config.DIMENSIONS.get,
                 horizontal=True, index=3, key="quit_by")
table = model.group_table(rows, [field])
table["actual"] = 100 * table["quits"] / table["employees"]
table["predicted"] = 100 * table[chosen] / table["employees"]
order = {"age": config.AGE_ORDER, "service": config.SERVICE_ORDER}.get(field)
if order:
    table = table.set_index(field).reindex([v for v in order if v in set(table[field])]).reset_index()
else:
    table = table.sort_values("actual", ascending=False).reset_index(drop=True)
low, high = model.interval(table["quits"], table["employees"])

figure = go.Figure()
figure.add_scatter(
    y=table[field], x=table["actual"], mode="markers", name="What happened (95% range)",
    marker={"color": ui.APRICOT, "size": 11, "symbol": "circle"},
    error_x={"type": "data", "symmetric": False, "array": high - table["actual"],
             "arrayminus": table["actual"] - low, "color": ui.APRICOT, "thickness": 2},
    customdata=table[["quits", "employees"]],
    hovertemplate="%{y}: %{x:.2f} per 100 (%{customdata[0]:,.0f} quits, "
                  "%{customdata[1]:,.0f} employees)<extra></extra>")
figure.add_scatter(
    y=table[field], x=table["predicted"], mode="markers", name="What the model predicted",
    marker={"color": ui.LAVENDER, "size": 13, "symbol": "diamond-open", "line": {"width": 2}},
    hovertemplate="%{y}: predicted %{x:.2f} per 100<extra></extra>")
figure.update_layout(title="Quits per 100 employees, Jan-Jun 2026",
                     xaxis={"rangemode": "tozero", "showgrid": True, "gridcolor": ui.GRID},
                     yaxis={"type": "category", "autorange": "reversed"})
with st.container(key="ratechart"):
    ui.show(figure, height=170 + 27 * len(table))
st.caption("Differences between groups are associations in these records, not causes. The "
           "prediction was made from earlier periods only.")

st.subheader("Look up a group")
left, right = st.columns([3, 2])
by = left.multiselect("Break down by", list(config.DIMENSIONS), default=["agency", "service"],
                      format_func=config.DIMENSIONS.get, max_selections=3, key="quit_break")
agencies = ["All agencies", *sorted(rows["agency"].unique())]
agency = right.selectbox("Agency", agencies, key="quit_agency")
subset = rows if agency == "All agencies" else rows[rows["agency"] == agency]
if not by:
    st.info("Choose at least one field to break the workforce down by.")
    st.stop()
everything = subset.groupby(by)["employees"].sum()
groups = model.group_table(subset, by)
hidden = len(everything) - len(groups)
if groups.empty:
    st.info(f"Every group here has fewer than {config.MIN_GROUP} employees, so none is shown.")
    st.stop()
low, high = model.interval(groups["quits"], groups["employees"])
predicted = 100 * groups[chosen] / groups["employees"]
below, above = model.predicted_range(groups[chosen], groups["employees"], result["dispersion"])
view = groups[by].rename(columns=config.DIMENSIONS)
view["Employees"] = groups["employees"].round().astype(int)
view["Quits"] = groups["quits"].round().astype(int)
view["Actual per 100"] = (100 * groups["quits"] / groups["employees"]).round(2)
view["95% range"] = [f"{a:.2f} to {b:.2f}" for a, b in zip(low, high)]
view["Predicted per 100"] = predicted.round(2)
view["Expected range (80%)"] = [f"{a:.2f} to {b:.2f}" for a, b in zip(below, above)]
view = view.sort_values("Predicted per 100", ascending=False)
st.dataframe(view, hide_index=True, width="stretch")
st.caption(f"{len(view):,} groups shown, highest predicted first. {hidden:,} with fewer than "
           f"{config.MIN_GROUP} employees are hidden. The expected range comes from past misses "
           f"and counting noise; in {test_name} it held for {result['range_coverage']:.0%} of "
           "agency, occupation and service groups.")
st.download_button("Download this table (CSV)", view.to_csv(index=False).encode("utf-8-sig"),
                   "federal_quit_rates.csv", "text/csv", on_click="ignore")

st.subheader("Why this period may be unusual")
periods = result["periods"]
names = config.NAMES
trend = go.Figure(go.Bar(
    x=names, y=100 * periods["quits"] / periods["employees"], marker_color=ui.APRICOT,
    marker_pattern_shape=["/" if n == test_name else "" for n in names],
    text=[f"{v:.1f}" for v in 100 * periods["quits"] / periods["employees"]],
    textposition="outside", cliponaxis=False,
    hovertemplate="%{x}: %{y:.2f} per 100<extra></extra>"))
trend.update_layout(title="Quits per 100, by half-year",
                    yaxis={"visible": False, "rangemode": "tozero"})
ui.show(trend, height=320, legend=False)
st.caption("The hatched bar is the period the model was tested on.")
exits = pd.DataFrame(meta["exits"]).T.fillna(0).astype(int)
counted = "Voluntary quit (counted)"
exits = exits[[counted, *sorted(c for c in exits.columns if c != counted)]]
st.markdown("**Every exit from federal service in these records, and which are counted**")
st.dataframe(exits.rename_axis("Period").reset_index(), hide_index=True, width="stretch")
st.caption(f"Source: {config.CREDIT} Downloaded {meta['downloaded']}. Work location is withheld "
           "by OPM for about half of employees, mostly in defence and law enforcement.")
