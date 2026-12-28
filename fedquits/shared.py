"""Cached loading for the pages. Only results saved by `fedquits.fit` are read, so the app
stays small. The data is public and the same for every visitor, so one shared cache is safe;
nothing a visitor uploads ever reaches it."""
from __future__ import annotations

import json

import streamlit as st

from . import config, fit


@st.cache_resource(show_spinner=False)
def meta() -> dict:
    return json.loads(config.META_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading the federal results...")
def results() -> dict:
    return fit.load()
