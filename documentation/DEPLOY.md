# Deployment

## Streamlit Community Cloud
Live at https://attrition-intelligence-sharmeel.streamlit.app. The steps used:

After a push, the hosted app can keep the old Python modules in memory and show errors. Restart it
with **Reboot app** in the Community Cloud dashboard; a change to `requirements.txt` also restarts it.

1. At https://share.streamlit.io choose **Create app**, then deploy from GitHub.
2. Repository `sharmeel33-source/employee-attrition-intelligence`, branch `main`, main file
   `app.py`.
3. Under **Advanced settings** choose **Python 3.12**. Changing it later means deleting the app
   and deploying again. No secrets are needed.
4. Deploy. Nothing is fitted online: the first page reads saved results, and the fictional IBM
   pages load the models saved in `models/`. After changing scikit-learn, numpy or the training
   code, run `scripts/train.py` and commit the new file; a test fails until you do.

Do not upload real personal data to a hosted copy.

## Which main file
Use `app.py`. `serve.py` wraps the same app in `st.App` to colour Streamlit's white loading
page. Streamlit's documentation describes starting such a file with `streamlit run`, but its
Community Cloud pages say nothing about it, and it has not been tried there. So the loading
page is white for a moment online. Nothing else differs.

## Memory
Measured on Linux with Python 3.12, two visitors opening every page: about 500 MB at peak.
Community Cloud guarantees 690 MB.

Community Cloud puts an app to sleep after 12 hours without visitors; the next visit wakes it.

## Local
See the README. `.streamlit/config.toml` limits uploads to 10 MB.
