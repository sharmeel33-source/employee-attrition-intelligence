"""Employee Attrition Intelligence System: run with `streamlit run app.py`."""
import streamlit as st

from attrition import config, ui

st.set_page_config(page_title="Attrition Intelligence", page_icon="📊", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

pages = [
    st.Page("views/overview.py", title="Executive Overview", default=True),
    st.Page("views/workforce.py", title="Workforce Analytics"),
    st.Page("views/ml_lab.py", title="ML Laboratory"),
    st.Page("views/prediction.py", title="Attrition Prediction"),
    st.Page("views/explainability.py", title="Explainable AI"),
    st.Page("views/fairness.py", title="Fairness & Responsible AI"),
    st.Page("views/data_management.py", title="Data Management"),
]
navigation = st.navigation(pages)
st.sidebar.warning("Fictional data. " + config.FICTIONAL_NOTICE.split(". ", 1)[1], icon="⚠️")
navigation.run()
