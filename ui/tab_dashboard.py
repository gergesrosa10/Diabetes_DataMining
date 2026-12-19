"""Tab: Dashboard."""

import altair as alt
import streamlit as st

from ui.common import show


def render(c):
    """Draw the Dashboard tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    cleaned, issues, q_score, raw, target, tests = c.cleaned, c.issues, c.q_score, c.raw, c.target, c.tests
    st.subheader("Overview")
    c = st.columns(6)
    c[0].metric("Rows (raw)", f"{len(raw):,}")
    c[1].metric("Rows (clean)", f"{len(cleaned):,}", delta=int(len(cleaned) - len(raw)))
    c[2].metric("Columns", raw.shape[1])
    c[3].metric("Missing cells (raw)", f"{int(raw.isna().sum().sum()):,}")
    c[4].metric("Duplicate rows (raw)", f"{int(raw.duplicated().sum()):,}")
    c[5].metric("Completeness score", f"{q_score}%")
    left, right = st.columns(2)
    with left:
        st.write(f"**Target distribution: {target}**")
        tv = cleaned[target].astype(str).value_counts().rename_axis("class").reset_index(name="count")
        tv["percent"] = (100 * tv["count"] / tv["count"].sum()).round(1)
        show(alt.Chart(tv).mark_arc(innerRadius=50).encode(theta="count:Q", color="class:N",
                                                           tooltip=["class", "count", "percent"]))
    with right:
        st.write("**Strongest relationships with the target**")
        if len(tests):
            top = tests.head(8)[["feature", "effect_size", "effect measure", "p_value"]]
            show(alt.Chart(top).mark_bar().encode(x="effect_size:Q", y=alt.Y("feature:N", sort="-x"),
                                                  tooltip=["feature", "effect_size", "effect measure", "p_value"]))
        else:
            st.info("Pick a target with 2–10 classes to see this.")
    if issues:
        with st.expander(f"Data-quality issues found in the raw file ({len(issues)})"):
            for i in issues:
                st.write("•", i)
    res_d = st.session_state.get("ml")
    if res_d and res_d["target"] == target:
        b = res_d["table"].iloc[0]
        st.success(f"Best model so far (ranked by {res_d['rank_by']}): **{b['Model']}**  (test F1 = {b['F1']:.3f}, accuracy = {b['Accuracy']:.3f}, AUC = {b['ROC AUC']:.3f})")
    else:
        st.info("No model trained yet: go to the Machine Learning tab.")
