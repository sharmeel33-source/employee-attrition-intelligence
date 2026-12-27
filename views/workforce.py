import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from attrition import config, data, ui

ui.header("Workforce Analytics", "Explore distributions and attrition comparisons.")
frame, source = ui.active_data()
st.write(f"**Data source:** {source}")

with st.sidebar:
    st.subheader("Filters")
    selections = {}
    for column in ["Department", "JobRole", "Gender", "OverTime", "BusinessTravel"]:
        selections[column] = st.multiselect(column, sorted(frame[column].dropna().astype(str).unique()))
    low, high = int(frame["Age"].min()), int(frame["Age"].max())
    ages = st.slider("Age", low, high, (low, high)) if low < high else (low, high)

view = frame[frame["Age"].between(*ages)]
for column, chosen in selections.items():
    if chosen:
        view = view[view[column].isin(chosen)]

if view.empty:
    st.warning("No records match these filters.")
    st.stop()

has_target = config.TARGET in view.columns
columns = st.columns(3)
columns[0].metric("Records in view", f"{len(view):,}")
if has_target:
    columns[1].metric("Attrition rate", f"{data.target_vector(view).mean():.1%}")
columns[2].metric("Median monthly income", f"{view['MonthlyIncome'].median():,.0f}")
if len(view) < 30:
    st.warning("Fewer than 30 records: rates are very uncertain.")

plot = view.copy()
if has_target:
    plot["Outcome"] = plot[config.TARGET].map({"No": "Stayed", "Yes": "Left"})
colour = "Outcome" if has_target else None
order = {"Outcome": ["Stayed", "Left"]}


def distribution(column: str, title: str):
    figure = px.histogram(plot, x=column, color=colour, category_orders=order,
                          histnorm="percent", barmode="group", nbins=25, title=title)
    figure.update_layout(yaxis_title="% of group", bargroupgap=0.05)
    return figure


tabs = st.tabs(["Departments & roles", "Age, tenure & pay", "Satisfaction & work",
                "Relationships", "Data checks"])

with tabs[0]:
    if has_target:
        pick = st.selectbox("Compare attrition by",
                            ["Department", "JobRole", "JobLevel", "Education", "EducationField",
                             "MaritalStatus", "Gender", "StockOptionLevel"])
        ui.show(ui.rate_bar(view, pick), legend=False, height=420)
        st.dataframe(data.attrition_by(view, pick), hide_index=True)
    else:
        st.info("No Attrition column in this file.")

with tabs[1]:
    left, right = st.columns(2)
    for index, (column, title) in enumerate([
            ("Age", "Age"), ("YearsAtCompany", "Years at company"),
            ("MonthlyIncome", "Monthly income"), ("YearsSinceLastPromotion", "Years since promotion"),
            ("YearsWithCurrManager", "Years with current manager"),
            ("TotalWorkingYears", "Total working years")]):
        with (left if index % 2 == 0 else right):
            ui.show(distribution(column, title))

with tabs[2]:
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

with tabs[3]:
    numeric = view[config.NUMERIC_FEATURES].copy()
    if has_target:
        numeric["Attrition"] = data.target_vector(view)
    numeric = numeric.loc[:, numeric.nunique() > 1]
    correlation = numeric.corr(method="spearman")
    heatmap = go.Figure(go.Heatmap(
        z=correlation, x=correlation.columns, y=correlation.columns, zmin=-1, zmax=1,
        colorscale=ui.DIVERGING, hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>"))
    heatmap.update_layout(title="Spearman rank correlation", yaxis_autorange="reversed")
    ui.show(heatmap, height=650, legend=False)
    left, right = st.columns(2)
    x = left.selectbox("X variable", config.NUMERIC_FEATURES,
                       index=config.NUMERIC_FEATURES.index("TotalWorkingYears"))
    y = right.selectbox("Y variable", config.NUMERIC_FEATURES,
                        index=config.NUMERIC_FEATURES.index("MonthlyIncome"))
    scatter = px.scatter(plot, x=x, y=y, color=colour, category_orders=order,
                         symbol=colour, opacity=0.7, title=f"{y} against {x}")
    ui.show(scatter, height=420)
    st.caption("Correlation describes association only.")

with tabs[4]:
    missing = data.quality_report(view)[["column", "missing", "missing_share"]]
    st.write(f"**Missing values:** {int(missing['missing'].sum())}")
    if missing["missing"].sum():
        st.dataframe(missing[missing["missing"] > 0], hide_index=True)
    st.write("**Outliers by the IQR rule** (unusual, not necessarily wrong)")
    st.dataframe(data.outlier_report(view), hide_index=True)
    column = st.selectbox("Box plot", config.NUMERIC_FEATURES,
                          index=config.NUMERIC_FEATURES.index("MonthlyIncome"))
    box = px.box(plot, x=column, y=colour, category_orders=order, title=f"{column} spread")
    ui.show(box, legend=False, height=280)
