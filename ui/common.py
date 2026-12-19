"""Helpers shared by app.py and the tab modules: chart display (+ downloads), cached loaders, the row filter."""
import hashlib
import os

import pandas as pd
import streamlit as st

from core import cleaning as cl
from core import stats as stt

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(APP_DIR, "data")


def show(chart, name="chart"):
    """Interactive Altair chart with a download button (HTML) under it. The chart's own menu (top right) saves PNG / SVG."""
    try:
        st.altair_chart(chart, width="stretch")
    except TypeError:
        st.altair_chart(chart, use_container_width=True)
    try:
        # same chart -> same key on every rerun; a counter keeps identical charts apart
        seen = st.session_state.setdefault("_chart_keys", {})
        digest = hashlib.md5(chart.to_json().encode("utf-8")).hexdigest()[:10]
        seen[digest] = seen.get(digest, 0) + 1
        key = f"dlh_{digest}_{seen[digest]}"
        try:
            st.download_button("⬇ Chart (HTML)", chart.to_html(), f"{name}.html", "text/html", key=key, on_click="ignore")
        except TypeError:              # older Streamlit has no on_click="ignore"
            st.download_button("⬇ Chart (HTML)", chart.to_html(), f"{name}.html", "text/html", key=key)
    except Exception:                  # the download button must never break the page
        pass


@st.cache_data(show_spinner="Reading file...")
def load_data(data: bytes, name: str, sheet):
    return cl.read_table(data, name, sheet)


@st.cache_data(show_spinner="Cleaning data...")
def run_cleaning(df, opts):
    return cl.clean_data(df, **opts)


@st.cache_data(show_spinner=False)
def run_tests(df, target):
    return stt.target_tests(df, target)


def filter_widget(df, key):
    """Optional filter (range / values / contains) used by the Explorer and the charts."""
    fcol = st.selectbox("Filter by column (optional)", ["(none)"] + list(df.columns), key=f"fcol_{key}")
    if fcol == "(none)":
        return df
    s = df[fcol]
    if pd.api.types.is_numeric_dtype(s) and s.dropna().nunique() > 10:
        lo, hi = float(s.min()), float(s.max())
        if lo == hi:
            return df
        a, b = st.slider(f"{fcol} range", lo, hi, (lo, hi), key=f"frng_{key}")
        return df[s.between(a, b)]
    if s.nunique() <= 50:
        picked = st.multiselect(f"{fcol} values", sorted(s.dropna().astype(str).unique()), key=f"fval_{key}")
        return df[s.astype(str).isin(picked)] if picked else df
    q = st.text_input(f"{fcol} contains", key=f"ftxt_{key}")
    return df[s.astype(str).str.contains(q, case=False, na=False)] if q else df
