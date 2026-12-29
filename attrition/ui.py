"""Shared Streamlit helpers and chart styling."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import config, data, labels, reports, train

# "Leavers" are apricot and "stayed" is dusty rose everywhere. Stayed is also hatched or
# hollow, so the two never depend on colour alone.
APRICOT, ROSE, LAVENDER, MINT, BUTTER = "#ffa96b", "#c4718d", "#b79cf0", "#74c9b4", "#e9d37c"
SERIES = [APRICOT, LAVENDER, MINT, BUTTER, ROSE]
BACKGROUND, SURFACE, GRID, INK, MUTED = "#2a1430", "#3d2147", "#5d3b68", "#eeded7", "#d0b9c8"
SEQUENTIAL = [[0, "#4a2a55"], [1, "#8f4a5c"]]
DIVERGING = [[0, "#6fd0b9"], [0.5, "#3d2147"], [1, APRICOT]]
OUTCOME = {"Stayed": ROSE, "Left": APRICOT}

px.defaults.color_discrete_sequence = SERIES

CSS = """
<style>
.stApp {background:radial-gradient(120% 70% at 85% -10%, #48214c 0%, #2a1430 60%) fixed;}
header[data-testid="stHeader"] {background:transparent;}
/* The header is see-through: only its own buttons should take clicks. */
header[data-testid="stHeader"], header[data-testid="stHeader"] [data-testid="stToolbar"]
  {pointer-events:none;}
header[data-testid="stHeader"] :is(button, a, [role="button"]) {pointer-events:auto;}
/* Streamlit fades out-of-date content while it works; keep it readable. */
[data-stale="true"] {opacity:.85 !important;}
/* the top padding clears Streamlit's header, which is 3.75rem high */
.block-container {padding:4.4rem 2.2rem 5rem; max-width:1180px;}
h1, h2, h3, .finding, .brand {font-family:Fraunces, serif; font-weight:600;}
h1 {font-family:'Nunito Sans', sans-serif !important; font-size:.82rem !important;
  letter-spacing:.2em; text-transform:uppercase; color:#ffc49a !important; padding:0 !important;}
h2, h3 {letter-spacing:-.005em; margin-top:1.6rem;}
.finding {font-size:clamp(1.6rem, 3.4vw, 2.7rem); line-height:1.18; max-width:24em; margin:0;
  color:#fbeee8; text-wrap:balance;}
.finding em {font-style:normal; color:#ffa96b;}
.lede {color:#d0b9c8; max-width:46em; margin:.2rem 0 0;}
.notice {margin:0; padding:.5rem 1.1rem; border-radius:999px; background:#55372b; color:#ffe2bd;
  font-size:.86rem; width:fit-content; max-width:100%;}
.brand {font-size:1.35rem; color:#fbeee8; margin:0 1.2rem 0 0; white-space:nowrap;}
.brand span {color:#ffa96b;}
.st-key-nav {align-items:center; gap:.3rem !important; flex-wrap:wrap; padding-bottom:.4rem;}
[class*="st-key-navgroup_"] {align-items:center; gap:.2rem !important; flex-wrap:wrap; width:auto !important;
  flex:0 1 auto !important;}
.tag {font-size:.68rem; font-weight:800; letter-spacing:.14em; text-transform:uppercase;
  color:#ffc49a; border:1px solid #8a6295; border-radius:999px; padding:.15rem .6rem;
  white-space:nowrap;}
.st-key-nav > div:has(> .st-key-navgroup_1) {flex:1 1 100% !important; width:100% !important;}
[data-tag], [data-tag] * {color:#2a1430 !important; fill:#2a1430 !important;}
.notice.real {background:#2f4540; color:#d5f4e4;}
.st-key-ratechart {overflow-x:auto;}
/* Streamlit pulls a link's box in by a few pixels, so its neighbour covered the bottom edge. */
.st-key-nav [data-testid="stElementContainer"]:has([data-testid="stPageLink"]) {margin:0 !important;}
.st-key-nav a {border-radius:999px; padding:.42rem .85rem; transition:background .2s;}
.st-key-nav a:hover {background:#4a2a55;}
.st-key-nav a p {font-weight:700; font-size:.92rem;}
.st-key-nav_on a {background:#ffa96b !important;}
.st-key-nav_on a p, .st-key-nav_on a span {color:#2a1430 !important;}
.st-key-controls, .st-key-switch {background:#3d2147; border-radius:2rem; padding:.9rem 1.4rem;
  margin-top:.6rem;}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primary"] p
  {color:#2a1430 !important; font-weight:700;}
[data-testid="stPlotlyChart"], iframe {border-radius:2rem; overflow:hidden;}
[data-testid="stMetric"] {border-left:5px solid #ffa96b; border-radius:6px; padding:.1rem 0 .1rem 1rem;}
[data-testid="stMetricValue"] {font-family:Fraunces, serif; font-size:2.3rem;}
[data-testid="stMetricLabel"] p {color:#d0b9c8;}
[data-testid="stColumn"]:nth-child(even) [data-testid="stMetric"] {border-left-color:#b79cf0;}
[data-testid="stExpander"] details {background:#3d2147; border-radius:1.4rem; border:0;}
[data-testid="stFileUploaderDropzone"] {background:#3d2147; border:2px dashed #8a6295;}
[data-testid="stFileChip"] > div:first-child {background:#6a4675 !important; color:#eeded7;}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {color:#d0b9c8; opacity:1;}
[data-testid="stSpinner"] {background:#3d2147; border-radius:1.1rem; padding:.9rem 1.2rem;}
[data-baseweb="tab-list"] {gap:.4rem; overflow-x:auto;}
.st-key-heatmap, .st-key-swarm {overflow-x:auto;}
.st-key-heatmap [data-testid="stPlotlyChart"] {min-width:660px;}
.st-key-swarm [data-testid="stPlotlyChart"] {min-width:580px;}
.empty {background:#3d2147; border-radius:2rem; padding:2rem; text-align:center;}
@media (min-width:900px) {
  .st-key-result {position:sticky; top:4.4rem; align-self:flex-start;}
  [data-testid="stColumn"]:has(.st-key-result) {align-self:stretch;}
}
@media (max-width:640px) {
  .block-container {padding:4.4rem 1rem 4rem;}
  .brand {width:100%;}
  .notice {border-radius:1rem;}
  .st-key-nav a {padding:.35rem .7rem; background:#3d2147;}
  .st-key-nav a > span:first-child {display:none;}
  .st-key-nav {row-gap:.6rem !important;}
  .st-key-nav > div:has(> [class*="st-key-navgroup_"]) {flex:1 1 100% !important; width:100% !important;}
  [class*="st-key-navgroup_"] {width:100% !important; row-gap:.4rem !important;}
  .tag {width:100%; border:0; padding:0;}
  .st-key-controls, .st-key-switch {padding:.9rem 1rem; border-radius:1.4rem;}
}
@media (prefers-reduced-motion:reduce) { * {transition:none !important; animation:none !important;} }
</style>
"""


def style(figure: go.Figure, height: int = 340, legend: bool = True) -> go.Figure:
    figure.update_layout(
        template="plotly_dark", height=height, paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
        font={"color": INK, "family": "Nunito Sans, sans-serif", "size": 13}, colorway=SERIES,
        margin={"l": 18, "r": 22, "t": 62, "b": 18}, title_x=0.03,
        title_font={"family": "Fraunces, serif", "size": 17},
        showlegend=legend, barcornerradius=12, bargap=0.32,
        hoverlabel={"bgcolor": "#4a2a55", "font_color": INK, "bordercolor": APRICOT},
        modebar={"bgcolor": "rgba(0,0,0,0)", "color": MUTED, "activecolor": APRICOT},
        # Below the plot, so it can wrap without colliding with the title.
        legend={"orientation": "h", "yanchor": "bottom", "yref": "container", "y": 0.01,
                "x": 0, "title_text": ""},
    )
    if legend:
        figure.update_layout(margin_b=96)
    figure.update_xaxes(showgrid=False, zeroline=False, automargin=True, linecolor=GRID)
    figure.update_yaxes(gridcolor=GRID, griddash="dot", zeroline=False, automargin=True)
    return figure


def show(figure: go.Figure, **kwargs) -> None:
    st.plotly_chart(style(figure, **kwargs), width="stretch", theme=None)


def rate_bar(frame: pd.DataFrame, column: str, title: str | None = None) -> go.Figure:
    """Attrition rate by category, with headcounts in the hover text."""
    table = data.attrition_by(frame, column)
    names = table[column].astype(str).map(labels.value)
    figure = go.Figure(go.Bar(
        y=names, x=table["rate"], orientation="h", marker_color=APRICOT,
        customdata=table[["leavers", "employees"]],
        hovertemplate="%{y}: %{x:.1%} (%{customdata[0]} of %{customdata[1]})<extra></extra>",
        text=[f"{r:.0%}" for r in table["rate"]], textposition="outside", cliponaxis=False,
    ))
    figure.update_layout(title=title or f"Share who left, by {labels.inline(column)}",
                         xaxis={"tickformat": ".0%", "rangemode": "tozero", "visible": False},
                         yaxis={"type": "category", "autorange": "reversed", "showgrid": False})
    return figure


def navigation_bar(groups: list, current) -> None:
    """`groups` is [(label, [(page, icon), ...]), ...]."""
    with st.container(key="nav", horizontal=True):
        st.html("<p class='brand'>Attrition <span>Intelligence</span></p>", width="content")
        for number, (label, pages) in enumerate(groups):
            with st.container(key=f"navgroup_{number}", horizontal=True):
                st.html(f"<span class='tag'>{label}</span>", width="content")
                for index, (page, icon) in enumerate(pages):
                    on = page.url_path == current.url_path
                    key = "nav_on" if on else f"nav_{number}_{index}"
                    with st.container(key=key, width="content"):
                        st.page_link(page, label=page.title, icon=f":material/{icon}:")


def header(title: str, finding: str, note: str = "") -> None:
    """A small page name, then one plain-English finding in large type.

    `finding` is HTML: escape anything that comes from a file before passing it in.
    Wrap the words to highlight in <em>.
    """
    st.title(title)
    st.html(f"<p class='finding'>{finding}</p>" + (f"<p class='lede'>{note}</p>" if note else ""))


@st.cache_data(show_spinner=False)
def bundled_data() -> pd.DataFrame:
    return data.load_dataset()


@st.cache_resource(show_spinner="Loading the models...")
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


def _set_mode() -> None:
    st.session_state["mode"] = "more" if st.session_state["more_toggle"] else "standard"


def _set_variant() -> None:
    st.session_state["variant"] = st.session_state["variant_radio"]


def current_variant() -> tuple[str, dict]:
    key = st.session_state.get("variant", config.DEFAULT_VARIANT)
    return key, bundle()["variants"][key]


def mode_switch() -> None:
    """The "Find more leavers" switch. Place it next to the results it changes."""
    st.session_state["more_toggle"] = st.session_state.get("mode") == "more"
    st.toggle("Find more leavers", key="more_toggle", on_change=_set_mode,
              help="Lowers the threshold. Finds more leavers, but raises false alarms and widens "
                   "the age gap. See the Fairness page.")
    if st.session_state.get("mode") == "more":
        st.warning("More leavers found, at the cost of more false alarms and a wider age gap.")


def model_controls(switch: bool = True) -> None:
    keys = list(config.VARIANTS)
    chosen = current_variant()[0]  # before the panel, so first-run training shows on its own
    with st.container(key="controls"):
        st.session_state["variant_radio"] = chosen
        st.radio("Model feature set", keys, key="variant_radio", horizontal=True,
                 format_func=config.VARIANTS.get, on_change=_set_variant)
        if switch:
            mode_switch()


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
