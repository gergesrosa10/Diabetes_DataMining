"""Tab: Exploratory Data Analysis."""

import altair as alt
import pandas as pd
import streamlit as st

from core import stats as stt
from ui.common import show


def render(c):
    """Draw the Exploratory Data Analysis tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    cleaned, insights, n_classes, num_cols, roles, target, tests = c.cleaned, c.insights, c.n_classes, c.num_cols, c.roles, c.target, c.tests
    st.subheader("Exploratory data analysis")
    st.write("**1) Descriptive statistics** (mean, median, mode, std, min, max, quartiles, skew)")
    st.dataframe(stt.describe_numeric(cleaned))
    st.write("**2) Group-by & aggregation**")
    gcols = st.columns(4)
    by = gcols[0].selectbox("Group by", [c for c in cleaned.columns if roles[c] != "id"],
                            index=list(c for c in cleaned.columns if roles[c] != "id").index(target) if target in cleaned.columns else 0)
    vcols = gcols[1].multiselect("Aggregate columns", [c for c in num_cols if c != by], default=[c for c in num_cols if c != by][:3])
    aggs = gcols[2].multiselect("Functions", list(stt.AGG_FUNCS), default=["mean", "median", "count"])
    nbins = gcols[3].slider("Groups for numeric 'group by'", 2, 8, 4)
    if vcols and aggs:
        st.dataframe(stt.group_aggregate(cleaned, by, vcols, aggs, nbins))
    else:
        st.info("Choose at least one column and one function.")
    st.write("**3) Correlation with the target**")
    if n_classes >= 2 and num_cols:
        codes = pd.Series(pd.factorize(cleaned[target])[0], index=cleaned.index)
        corr_t = cleaned[num_cols].apply(lambda s: s.corr(codes)).drop(labels=[target], errors="ignore").dropna()
        ct = corr_t.rename("correlation").reset_index().rename(columns={"index": "feature"})
        ct["abs"] = ct["correlation"].abs()
        show(alt.Chart(ct).mark_bar().encode(x="correlation:Q", y=alt.Y("feature:N", sort=alt.EncodingSortField("abs", order="descending")),
                                             color=alt.Color("correlation:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1])),
                                             tooltip=["feature", alt.Tooltip("correlation:Q", format=".3f")]))
    st.write("**4) Statistical tests: is each feature related to the target?**")
    if len(tests):
        st.caption("Numeric feature: Welch t-test (2 classes) or ANOVA. Categorical feature: chi-square test. "
                   "p < 0.05 = statistically significant; the effect size tells how big the difference is.")
        st.dataframe(tests.style.format({"statistic": "{:.2f}", "p_value": "{:.3g}", "effect_size": "{:.3f}"}))
        st.write("**Key findings (auto-generated)**")
        for i in insights:
            st.markdown("• " + i)
    else:
        st.info("Select a target with 2–10 classes to run the tests.")
    st.write("**5) Patterns, trends and anomalies**")
    st.markdown("Use the **Visualization** tab for univariate (histogram), bivariate (scatter, box plot, bar) and "
                "multivariate (correlation heatmap) analysis. Skewed columns (|skew| > 1 in the table above) and the "
                "outlier table in *Data Cleaning* point to anomalies.")
