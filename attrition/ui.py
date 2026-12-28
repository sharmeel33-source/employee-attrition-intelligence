"""Shared Streamlit helpers and chart styling."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import config, data, reports, train

# Validated for colour-vision deficiency on the card surface (#111a2e); fixed order.
BLUE, TEAL, AMBER, VIOLET, RED = "#3987e5", "#199e70", "#c98500", "#9085e9", "#e66767"
SERIES = [BLUE, TEAL, AMBER, VIOLET, RED]
SURFACE, GRID, INK, MUTED = "#111a2e", "#26324d", "#f5f7fb", "#a9b4c9"
SEQUENTIAL = [[0, "#14213a"], [1, "#6da7ec"]]
DIVERGING = [[0, "#e66767"], [0.5, "#383835"], [1, "#3987e5"]]

px.defaults.color_discrete_sequence = SERIES

CSS = """
<style>
[data-testid="stMetric"] {background:#111a2e; border:1px solid #26324d; border-radius:12px;
  padding:14px 16px;}
[data-testid="stMetricValue"] {font-size:1.7rem;}
.block-container {padding-top:2.5rem;}
</style>
"""


def style(figure: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    figure.update_layout(
        template="plotly_dark", height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"color": INK}, colorway=SERIES, margin={"l": 10, "r": 10, "t": 48, "b": 10}, title_x=0.02,
        showlegend=legend, barcornerradius=4,
        # Below the plot, so it can wrap without colliding with the title.
        legend={"orientation": "h", "yanchor": "bottom", "yref": "container", "y": 0.0,
                "x": 0, "title_text": ""},
    )
    if legend:
        figure.update_layout(margin_b=80)
    figure.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, automargin=True)
    return figure


def show(figure: go.Figure, **kwargs) -> None:
    st.plotly_chart(style(figure, **kwargs), width="stretch", theme=None)


def rate_bar(frame: pd.DataFrame, column: str, title: str | None = None) -> go.Figure:
    """Attrition rate by category, with headcounts in the hover text."""
    table = data.attrition_by(frame, column)
    labels = table[column].astype(str)
    figure = go.Figure(go.Bar(
        y=labels, x=table["rate"], orientation="h", marker_color=BLUE,
        customdata=table[["leavers", "employees"]],
        hovertemplate="%{y}: %{x:.1%} (%{customdata[0]} of %{customdata[1]})<extra></extra>",
        text=[f"{r:.0%}" for r in table["rate"]], textposition="outside", cliponaxis=False,
    ))
    figure.update_layout(title=title or f"Attrition rate by {column}",
                         xaxis={"tickformat": ".0%", "rangemode": "tozero"},
                         yaxis={"type": "category", "autorange": "reversed"})
    return figure


@st.cache_data(show_spinner=False)
def bundled_data() -> pd.DataFrame:
    return data.load_dataset()


@st.cache_resource(show_spinner="Training models (first run only, about a minute)...")
def _trained() -> dict:
    existing = train.load_bundle()
    if existing is not None:
        return existing
    built = train.train_bundle()
    try:
        train.save_bundle(built)
    except OSError:
        pass  # read-only hosting: keep the in-memory models
    return built


def bundle() -> dict:
    return train.with_mode(_trained(), st.session_state.get("mode", "standard"))


def active_data() -> tuple[pd.DataFrame, str]:
    """The uploaded dataset for this session if one is in use, otherwise the bundled one."""
    uploaded = st.session_state.get("uploaded_frame")
    if uploaded is not None:
        return uploaded, "Your uploaded file (this session only)"
    return bundled_data(), "Bundled IBM fictional dataset"


def variant_picker() -> tuple[str, dict]:
    keys = list(config.VARIANTS)
    current = st.session_state.get("variant", config.DEFAULT_VARIANT)
    key = st.sidebar.radio("Model feature set", keys, index=keys.index(current),
                           format_func=config.VARIANTS.get)
    st.session_state["variant"] = key
    more = st.sidebar.toggle(
        "Find more leavers", value=st.session_state.get("mode") == "more",
        help="Lowers the threshold. Finds more leavers, but raises false alarms and widens "
             "the age gap. See the Fairness page.")
    st.session_state["mode"] = "more" if more else "standard"
    if more:
        st.sidebar.warning("More leavers found, at the cost of more false alarms and a wider age gap.")
    return key, bundle()["variants"][key]


def header(title: str, caption: str) -> None:
    st.title(title)
    st.caption(caption)
    st.caption("⚠️ Fictional IBM demonstration data. Not real employees.")


def downloads(sections: dict[str, pd.DataFrame], stem: str, title: str) -> None:
    left, middle, right = st.columns(3)
    left.download_button("Download CSV", reports.to_csv(sections), f"{stem}.csv", "text/csv",
                         key=f"{stem}-csv", width="stretch", on_click="ignore")
    middle.download_button(
        "Download Excel", reports.to_excel(sections), f"{stem}.xlsx",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=f"{stem}-xlsx", width="stretch", on_click="ignore")
    right.download_button("Download PDF", reports.to_pdf(title, sections), f"{stem}.pdf",
                          "application/pdf", key=f"{stem}-pdf", width="stretch", on_click="ignore")
