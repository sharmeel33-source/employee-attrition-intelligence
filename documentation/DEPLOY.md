# Deployment

## Streamlit Community Cloud
1. At https://share.streamlit.io choose **Create app**, then deploy from GitHub.
2. Repository `sharmeel33-source/employee-attrition-intelligence`, branch `main`, main file
   `app.py`.
3. Under **Advanced settings** choose **Python 3.12**. Changing it later means deleting the app
   and deploying again. No secrets are needed.
4. Deploy. The first page reads saved results, so it needs no fitting. The fictional IBM pages
   train their models on first use.

Do not upload real personal data to a hosted copy.

## Which main file
Use `app.py`. `serve.py` wraps the same app in `st.App` to colour Streamlit's white loading
page. Streamlit's documentation describes starting such a file with `streamlit run`, but its
Community Cloud pages say nothing about it, and it has not been tried there. So the loading
page is white for a moment online. Nothing else differs.

## Memory
MEMORY_LINE

Community Cloud puts an app to sleep after 12 hours without visitors; the next visit wakes it.

## Local
See the README. `.streamlit/config.toml` limits uploads to 10 MB.
