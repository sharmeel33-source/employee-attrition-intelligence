# Deployment

Nothing has been deployed. These steps have **not been run**.

## Streamlit Community Cloud
1. Push this folder to a GitHub repository.
2. At https://share.streamlit.io choose "Create app", pick the repository, branch `main`,
   file `app.py`, and Python 3.10 under advanced settings.
3. The first visit trains the models (about 30 seconds locally, likely slower there).

No secrets are needed. Do not upload real personal data to a hosted copy.

## Local
See the README. `.streamlit/config.toml` limits uploads to 10 MB.

`app.py` as the main file shows Streamlit's white page for a moment while loading. Running
`serve.py` avoids that. It has been tested on this computer only, not on Streamlit Community Cloud.
