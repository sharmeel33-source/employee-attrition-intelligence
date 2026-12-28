"""Employee Attrition Intelligence System: run with `streamlit run app.py`."""
import streamlit as st

from attrition import config, ui

st.set_page_config(page_title="Attrition Intelligence", page_icon=":material/diversity_1:",
                   layout="wide")
st.html(ui.CSS)

PAGES = [
    ("views/overview.py", "Overview", "scatter_plot"),
    ("views/workforce.py", "People", "groups"),
    ("views/ml_lab.py", "Models", "science"),
    ("views/prediction.py", "Predict", "speed"),
    ("views/explainability.py", "Why", "psychology_alt"),
    ("views/fairness.py", "Fairness", "balance"),
    ("views/data_management.py", "Data", "folder_open"),
]
pages = [st.Page(path, title=title, default=not index)
         for index, (path, title, _) in enumerate(PAGES)]
navigation = st.navigation(pages, position="hidden")
ui.navigation_bar([(page, icon) for page, (_, _, icon) in zip(pages, PAGES)], navigation)
st.html(f"<p class='notice'><b>Fictional data.</b> "
        f"{config.FICTIONAL_NOTICE.split('. ', 1)[1]}</p>")
navigation.run()
