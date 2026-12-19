"""Tab: Data Explorer."""

import pandas as pd
import streamlit as st

from core import stats as stt
from ui.common import filter_widget


def render(c):
    """Draw the Data Explorer tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    cleaned, encoded, filled, raw = c.cleaned, c.encoded, c.filled, c.raw
    st.subheader("Interactive data explorer")
    view = st.radio("Dataset", ["Raw", "Cleaned (before filling)", "Missing handled", "Encoded"], horizontal=True)
    data = {"Raw": raw, "Cleaned (before filling)": cleaned, "Missing handled": filled, "Encoded": encoded}[view]
    c = st.columns(4)
    c[0].metric("Rows", f"{len(data):,}")
    c[1].metric("Columns", data.shape[1])
    c[2].metric("Missing cells", f"{int(data.isna().sum().sum()):,}")
    c[3].metric("Duplicate rows", f"{int(data.duplicated().sum()):,}")
    n_show = st.slider("Rows to preview", 5, 50, 10)
    cols = st.multiselect("Columns to show", list(data.columns), default=list(data.columns)[:12])
    shown = cols or list(data.columns)
    st.write("**First records**")
    st.dataframe(data[shown].head(n_show))
    st.write("**Last records**")
    st.dataframe(data[shown].tail(n_show))
    st.write("**Column types**")
    r_data = stt.column_roles(data)
    st.dataframe(pd.DataFrame({"dtype": data.dtypes.astype(str), "role": pd.Series(r_data), "missing": data.isna().sum(),
                               "unique": data.nunique()}))
    cn, cc = st.columns(2)
    cn.write("**Numerical columns**")
    cn.write(", ".join(data.select_dtypes(include="number").columns) or "none")
    cc.write("**Categorical columns**")
    cc.write(", ".join(c for c in data.columns if not pd.api.types.is_numeric_dtype(data[c])) or "none (all numeric)")
    st.write("**Descriptive statistics: numeric**")
    st.dataframe(stt.describe_numeric(data))
    cat_desc = stt.describe_categorical(data)
    if len(cat_desc):
        st.write("**Descriptive statistics: categorical**")
        st.dataframe(cat_desc)
    st.write("**Filter and search**")
    filtered = filter_widget(data, "explorer")
    st.caption(f"{len(filtered):,} rows match (showing the first 1,000)")
    st.dataframe(filtered[shown].head(1000))
    vc_col = st.selectbox("Value counts for", list(data.columns), key="vc_col")
    st.dataframe(data[vc_col].value_counts(dropna=False).rename("count"))
