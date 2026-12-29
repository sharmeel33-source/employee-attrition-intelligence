import html

import plotly.graph_objects as go
import streamlit as st

from attrition import config, data, labels, reports, ui

top = st.container()
st.subheader("Upload a CSV")
st.info("Uploaded files are held in memory for your browser session only; this app does not "
        "write them to disk. On a hosted deployment the file is still sent to the host, so "
        "do not upload real personal data. Uploads never retrain the models.")

candidate = None
upload = st.file_uploader("CSV file with the same columns as the bundled dataset", type=["csv"])
if upload is not None:
    try:
        candidate = data.read_csv(upload.getvalue())
    except data.DataError as error:
        st.error(str(error))
    else:
        result = data.validate(candidate)
        for message in result.errors:
            st.error(message)
        if result.ok:
            st.success(f"Passed validation: {len(candidate):,} rows.")
            if st.button("Use this file for Overview and Workforce pages", type="primary"):
                st.session_state["uploaded_frame"] = candidate
                st.rerun()
        else:
            st.warning("Fix the errors above before this file can be used.")

if st.session_state.get("uploaded_frame") is not None:
    if st.button("Discard uploaded data and return to the bundled dataset"):
        del st.session_state["uploaded_frame"]
        st.rerun()

if candidate is not None:
    frame, source = candidate, f"Uploaded file: {upload.name}"
else:
    frame, source = ui.active_data()
outliers = data.outlier_report(frame)
with top:
    missing = int(data.quality_report(frame)["missing"].sum())
    gaps = "none of them missing" if not missing else f"<em>{missing:,}</em> of them missing"
    ui.header("Data Management",
              f"<em>{len(frame):,} records</em> with {frame.shape[1]} columns of values, {gaps}.",
              f"{html.escape(source)}. The chart shows values far from the usual range.")
    shown = outliers.head(12)[::-1]
    figure = go.Figure(go.Bar(x=shown["share"], y=shown["column"].map(labels.label), orientation="h",
                              marker_color=ui.LAVENDER, customdata=shown["outliers"],
                              text=[f"{v:.0%}" for v in shown["share"]], textposition="outside",
                              cliponaxis=False,
                              hovertemplate="%{y}: %{customdata} rows (%{x:.1%})<extra></extra>"))
    figure.update_layout(title="Rows outside the usual range (IQR)",
                         xaxis={"visible": False, "rangemode": "tozero"})
    ui.show(figure, height=420, legend=False)

st.markdown("**Preview** (identifier column hidden)")
st.dataframe(labels.table(frame.drop(columns=["EmployeeNumber"], errors="ignore").head(20)),
             hide_index=True)

result = data.validate(frame)
st.write("**Validation findings**")
if not result.errors and not result.warnings:
    st.success("No validation problems found.")
for message in result.errors:
    st.error(message)
for message in result.warnings:
    st.warning(message)

st.write("**Column quality**")
st.dataframe(labels.table(data.quality_report(frame)), hide_index=True)
st.write("**Outliers (IQR rule)**")
st.dataframe(labels.table(outliers), hide_index=True)

st.subheader("Processing summary")
dropped = [c for c in config.DROP_COLUMNS if c in frame.columns]
st.markdown(f"""
- Rows: {len(frame):,} · columns: {frame.shape[1]}
- Not used for modelling: {', '.join(map(labels.label, dropped)) or 'none'} (identifier or constant)
- Inside the model pipeline, fitted on training data only: median / most-frequent
  imputation, three ratio features, standard scaling and one-hot encoding
""")
st.subheader("Data quality report")
ui.downloads(reports.quality(frame), "data_quality", "Data quality report")
