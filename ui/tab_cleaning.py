"""Tab: Data Cleaning (results)."""

import altair as alt
import pandas as pd
import streamlit as st

from ui.common import show


def render(c):
    """Draw the Data Cleaning (results) tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    clean_log, cleaned, issues, num_cols, out_table, q_score, quality_table, raw = c.clean_log, c.cleaned, c.issues, c.num_cols, c.out_table, c.q_score, c.quality_table, c.raw
    out_action = c.out_action
    st.subheader("Cleaning result")
    if out_action != "Keep (report only)":
        st.warning("Outlier action is not 'Keep': the bounds are computed on ALL rows before the train/test split, which leaks a little "
                   "information from the test rows into the training data. Keep 'Keep (report only)' for the cleanest evaluation, or say so in the report.")
    c1, c2 = st.columns(2)
    c1.metric("Rows before", f"{len(raw):,}")
    c2.metric("Rows after", f"{len(cleaned):,}", delta=int(len(cleaned) - len(raw)))
    st.write("**What was done**")
    for line in clean_log:
        st.write("•", line)
    with st.expander("Why these steps? (justification)"):
        st.markdown(
            "- **Duplicates** repeat the same information and make the model over-trust those rows.\n"
            "- **Hidden missing words / zeros that mean missing**: the machine would read them as real values and learn from wrong data.\n"
            "- **Impossible-value rules** (e.g. age > 120) catch typing mistakes; they become NaN and are imputed.\n"
            "- **Outliers (IQR / Z-score)** are reported first: in medical data an extreme value can be real (e.g. very high insulin), "
            "so the default is *Keep*; cap/remove only when you believe it is an error. Thresholds are computed on the whole table "
            "(a small leakage risk), which is another reason the default is to keep.\n"
            "- **Median imputation** is the default because it is not pulled by skew and outliers.")
    st.write("**Outliers**")
    if len(out_table):
        st.dataframe(out_table.round(2))
        show(alt.Chart(out_table).mark_bar().encode(x="outliers:Q", y=alt.Y("column:N", sort="-x"),
                                                    tooltip=["column", "outliers", "percent", "lower bound", "upper bound"]))
    else:
        st.info("No numeric columns selected for the outlier check.")
    ocols = [c for c in num_cols if c in raw.columns and pd.api.types.is_numeric_dtype(raw[c])]
    if ocols:
        ocol = st.selectbox("Boxplot: raw vs cleaned", ocols, key="out_col")
        rv = pd.to_numeric(raw[ocol], errors="coerce").dropna()
        cv = pd.to_numeric(cleaned[ocol], errors="coerce").dropna()
        b1 = alt.Chart(pd.DataFrame({ocol: rv})).mark_boxplot(extent=1.5).encode(y=alt.Y(f"{ocol}:Q")).properties(title="Raw", width=250)
        b2 = alt.Chart(pd.DataFrame({ocol: cv})).mark_boxplot(extent=1.5, color="#2ca02c").encode(y=alt.Y(f"{ocol}:Q")).properties(title="Cleaned", width=250)
        show(alt.hconcat(b1, b2).resolve_scale(y="independent"))
    st.write("**Cleaned data (first 20 rows)**")
    st.dataframe(cleaned.head(20))
    with st.expander("Automatic data-quality report (raw file)"):
        st.metric("Completeness score", f"{q_score}%")
        for i in issues:
            st.write("•", i)
        st.dataframe(quality_table)
