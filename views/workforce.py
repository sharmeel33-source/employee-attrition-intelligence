import html

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from attrition import config, data, labels, ui

frame, source = ui.active_data()
top = st.container()

with st.expander("Filter records"):
    selections = {}
    columns = st.columns(3)
    for index, column in enumerate(["Department", "JobRole", "Gender", "OverTime", "BusinessTravel"]):
        selections[column] = columns[index % 3].multiselect(
            labels.label(column), sorted(frame[column].dropna().astype(str).unique()),
            format_func=labels.value)
    low, high = int(frame["Age"].min()), int(frame["Age"].max())
    ages = columns[2].slider("Age", low, high, (low, high)) if low < high else (low, high)

view = frame[frame["Age"].between(*ages)]
for column, chosen in selections.items():
    if chosen:
        view = view[view[column].isin(chosen)]

if view.empty:
    with top:
        ui.header("Workforce Analytics", "No records match these filters.")
    st.warning("No records match these filters. Open \"Filter records\" and remove one.")
    st.stop()

has_target = config.TARGET in view.columns
with top:
    finding = st.container()
    if has_target:
        pick = st.selectbox("Compare attrition by",
                            ["Department", "JobRole", "JobLevel", "Education", "EducationField",
                             "MaritalStatus", "Gender", "StockOptionLevel"], index=1,
                            format_func=labels.label)
        table = data.attrition_by(view, pick)
        high = table.loc[table["rate"].idxmax()]
        with finding:
            ui.header("Workforce Analytics",
                      f"By {labels.inline(pick)}, the share who left is highest for "
                      f"<em>{html.escape(str(labels.value(high[pick])))}"
                      f"</em>: {high['rate']:.0%} ({high['leavers']:.0f} of {high['employees']:.0f}).",
                      f"Data source: {html.escape(source)}. An association, not a cause.")
        ui.show(ui.rate_bar(view, pick), legend=False, height=460)
    else:
        with finding:
            ui.header("Workforce Analytics", f"<em>{len(view):,} records</em> are in view.",
                      "No Attrition column in this file.")

columns = st.columns([2, 2, 3])
columns[0].metric("Records in view", f"{len(view):,}")
if has_target:
    columns[1].metric("Attrition rate", f"{data.target_vector(view).mean():.1%}")
columns[2].metric("Median monthly income", f"{view['MonthlyIncome'].median():,.0f}")
if len(view) < 30:
    st.warning("Fewer than 30 records: rates are very uncertain.")
if has_target:
    with st.expander("Table behind the chart"):
        st.dataframe(labels.table(table), hide_index=True)

plot = view.copy()
if has_target:
    plot["Outcome"] = plot[config.TARGET].map({"No": "Stayed", "Yes": "Left"})
colour = "Outcome" if has_target else None
order = {"Outcome": ["Stayed", "Left"]}


def distribution(column: str, title: str):
    figure = px.histogram(plot, x=column, color=colour, category_orders=order,
                          histnorm="percent", barmode="group", nbins=25, title=title,
                          color_discrete_map=ui.OUTCOME, pattern_shape=colour,
                          pattern_shape_map={"Stayed": "/", "Left": ""},
                          color_discrete_sequence=[ui.APRICOT], labels=labels.LABELS)
    figure.update_layout(yaxis_title="% of group", bargroupgap=0.05)
    return figure


tabs = st.tabs(["Age, tenure & pay", "Satisfaction & work", "Relationships", "Data checks"])

with tabs[0]:
    left, right = st.columns(2)
    for index, (column, title) in enumerate([
            ("Age", "Age"), ("YearsAtCompany", "Years at company"),
            ("MonthlyIncome", "Monthly income"), ("YearsSinceLastPromotion", "Years since promotion"),
            ("YearsWithCurrManager", "Years with current manager"),
            ("TotalWorkingYears", "Total working years")]):
        with (left if index % 2 == 0 else right):
            ui.show(distribution(column, title))

with tabs[1]:
    if has_target:
        picks = ["JobSatisfaction", "WorkLifeBalance", "OverTime", "BusinessTravel",
                 "EnvironmentSatisfaction", "RelationshipSatisfaction", "JobInvolvement"]
        left, right = st.columns(2)
        for index, column in enumerate(picks):
            with (left if index % 2 == 0 else right):
                ui.show(ui.rate_bar(view, column), legend=False, height=260)
        st.caption("Satisfaction scales run from 1 (low) to 4 (high).")
    else:
        st.info("No Attrition column in this file.")

with tabs[2]:
    numeric = view[config.NUMERIC_FEATURES].copy()
    if has_target:
        numeric["Attrition"] = data.target_vector(view)
    numeric = numeric.loc[:, numeric.nunique() > 1]
    correlation = numeric.corr(method="spearman")
    heatmap = go.Figure(go.Heatmap(
        z=correlation, x=[labels.label(c) for c in correlation.columns],
        y=[labels.label(c) for c in correlation.columns], zmin=-1, zmax=1,
        colorscale=ui.DIVERGING, hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    heatmap.update_layout(title="Spearman rank correlation", yaxis_autorange="reversed")
    with st.container(key="heatmap"):
        ui.show(heatmap, height=650, legend=False)
    st.caption("Apricot is a positive correlation, mint a negative one; hover for the number.")
    left, right = st.columns(2)
    x = left.selectbox("X variable", config.NUMERIC_FEATURES,
                       index=config.NUMERIC_FEATURES.index("TotalWorkingYears"),
                       format_func=labels.label)
    y = right.selectbox("Y variable", config.NUMERIC_FEATURES,
                        index=config.NUMERIC_FEATURES.index("MonthlyIncome"),
                        format_func=labels.label)
    scatter = px.scatter(plot, x=x, y=y, color=colour, category_orders=order,
                         symbol=colour, opacity=0.8, title=f"{labels.label(y)} against {labels.inline(x)}",
                         labels=labels.LABELS,
                         color_discrete_map=ui.OUTCOME,
                         symbol_map={"Stayed": "circle-open", "Left": "circle"})
    ui.show(scatter, height=420)
    st.caption("Correlation describes association only.")

with tabs[3]:
    missing = data.quality_report(view)[["column", "missing", "missing_share"]]
    st.write(f"**Missing values:** {int(missing['missing'].sum())}")
    if missing["missing"].sum():
        st.dataframe(labels.table(missing[missing["missing"] > 0]), hide_index=True)
    st.write("**Outliers by the IQR rule** (unusual, not necessarily wrong)")
    st.dataframe(labels.table(data.outlier_report(view)), hide_index=True)
    column = st.selectbox("Box plot", config.NUMERIC_FEATURES,
                          index=config.NUMERIC_FEATURES.index("MonthlyIncome"),
                          format_func=labels.label)
    box = px.box(plot, x=column, y=colour, category_orders=order, labels=labels.LABELS,
                 title=f"{labels.label(column)} spread",
                 color_discrete_map=ui.OUTCOME, color_discrete_sequence=[ui.APRICOT])
    ui.show(box, legend=False, height=280)
