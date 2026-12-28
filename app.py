"""Employee Attrition Intelligence System: run with `streamlit run app.py`."""
import streamlit as st

from attrition import config, ui

st.set_page_config(page_title="Attrition Intelligence", page_icon=":material/diversity_1:",
                   layout="wide")
st.html(ui.CSS)

# The REAL-data model comes first. The IBM pages are a separate, fictional example, and the
# two never share data.
GROUPS = [
    ("REAL data", [
        ("views/quit_rates.py", "Quit rates", "trending_up"),
        ("views/quit_check.py", "Rate check", "rule"),
    ]),
    ("FICTIONAL example", [
        ("views/overview.py", "Overview", "scatter_plot"),
        ("views/workforce.py", "People", "groups"),
        ("views/ml_lab.py", "Models", "science"),
        ("views/prediction.py", "Predict", "speed"),
        ("views/explainability.py", "Why", "psychology_alt"),
        ("views/fairness.py", "Fairness", "balance"),
        ("views/data_management.py", "Data", "folder_open"),
    ]),
]
groups = [(name, [(st.Page(path, title=title, default=path == "views/quit_rates.py"), icon)
                  for path, title, icon in entries]) for name, entries in GROUPS]
navigation = st.navigation([page for _, entries in groups for page, _ in entries],
                           position="hidden")
ui.navigation_bar(groups, navigation)
if navigation.url_path in [page.url_path for page, _ in groups[0][1]]:
    st.html("<p class='notice real'><b>Real data.</b> Counts of U.S. federal civilian employees "
            "published by the Office of Personnel Management. Results are about groups, never "
            "individuals.</p>")
else:
    st.html(f"<p class='notice'><b>Fictional example.</b> "
            f"{config.FICTIONAL_NOTICE.split('. ', 1)[1]}</p>")
navigation.run()
