"""Tab: Visualization."""

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from core import stats as stt
from ui.common import filter_widget, show


def render(c):
    """Draw the Visualization tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    cleaned, target = c.cleaned, c.target
    def show_chart(chart):
        show(chart, name=kind.lower().replace(" ", "_"))

    st.subheader("Interactive visualizations")
    st.caption("Choose a chart type and the columns. Hover for tooltips; scatter plots zoom/pan; the button under a chart downloads it (HTML); the chart's own menu saves PNG / SVG.")
    vdf = filter_widget(cleaned, "viz")
    st.caption(f"{len(vdf):,} of {len(cleaned):,} rows used in the charts.")
    vnum = vdf.select_dtypes(include="number").columns.tolist()
    vcat = [c for c in vdf.columns if stt.column_roles(vdf)[c] in ("categorical", "discrete") and vdf[c].nunique() <= 30]
    kinds = ["Histogram", "Bar chart", "Pie chart", "Box plot", "Scatter plot", "Line chart", "Correlation heatmap", "Count plot"]
    kind = st.selectbox("Chart type", kinds)
    if len(vdf) < 5:
        st.warning("Too few rows after filtering.")
    elif kind == "Histogram" and vnum:
        c1, c2, c3 = st.columns(3)
        col = c1.selectbox("Column", vnum, key="h_col")
        split = c2.selectbox("Split by (optional)", ["(none)"] + vcat, key="h_split")
        bins = c3.slider("Bins", 5, 60, 25)
        v = pd.to_numeric(vdf[col], errors="coerce")
        tmp = pd.DataFrame({"v": v})
        if split != "(none)":
            tmp["group"] = vdf[split].astype(str)
        edges = np.linspace(v.min(), v.max() + 1e-9, bins + 1)
        tmp["bin"] = pd.cut(tmp["v"], edges, include_lowest=True)
        keys = ["bin"] + (["group"] if split != "(none)" else [])
        agg = tmp.groupby(keys, observed=True).size().reset_index(name="count")
        agg["start"] = agg["bin"].map(lambda b: b.left)
        agg["end"] = agg["bin"].map(lambda b: b.right)
        agg = agg.drop(columns="bin")
        enc = dict(x=alt.X("start:Q", bin="binned", title=col), x2="end:Q", y="count:Q",
                   tooltip=[c for c in agg.columns if c not in ("start", "end")] + ["start", "end"])
        if split != "(none)":
            enc["color"] = "group:N"
        show_chart(alt.Chart(agg).mark_bar().encode(**enc))
        sk = v.skew()
        st.caption(f"Insight: mean = {v.mean():.2f}, median = {v.median():.2f}, skew = {sk:.2f} "
                   f"({'right-skewed: a few very large values' if sk > 0.5 else 'left-skewed' if sk < -0.5 else 'roughly symmetric'}).")
    elif kind == "Bar chart" and vcat and vnum:
        c1, c2, c3 = st.columns(3)
        cc = c1.selectbox("Category", vcat, key="b_cat")
        vv = c2.selectbox("Value", vnum, key="b_val")
        fn = c3.selectbox("Aggregation", ["mean", "median", "sum", "max", "min", "count"], key="b_fn")
        bd = vdf.groupby(vdf[cc].astype(str))[vv].agg(fn).reset_index()
        bd.columns = ["category", "value"]
        show_chart(alt.Chart(bd).mark_bar().encode(x=alt.X("category:N", sort="-y"), y=alt.Y("value:Q", title=f"{fn} of {vv}"),
                                             tooltip=["category", alt.Tooltip("value:Q", format=".2f")]))
        hi, lo = bd.loc[bd["value"].idxmax()], bd.loc[bd["value"].idxmin()]
        st.caption(f"Insight: the {fn} of {vv} is highest for {cc} = {hi['category']} ({hi['value']:.2f}) and lowest for {lo['category']} ({lo['value']:.2f}).")
    elif kind == "Pie chart" and vcat:
        c1, c2 = st.columns(2)
        cc = c1.selectbox("Category", vcat, key="p_cat")
        topn = c2.slider("Show top N categories", 3, 15, 8)
        cnt = vdf[cc].astype(str).value_counts()
        if len(cnt) > topn:
            cnt = pd.concat([cnt.head(topn), pd.Series({"Other": cnt.iloc[topn:].sum()})])
        pdat = cnt.rename_axis("category").reset_index(name="count")
        pdat["percent"] = (100 * pdat["count"] / pdat["count"].sum()).round(1)
        show_chart(alt.Chart(pdat).mark_arc().encode(theta="count:Q", color="category:N", tooltip=["category", "count", "percent"]))
        st.caption(f"Insight: '{pdat.iloc[0]['category']}' is the largest group ({pdat.iloc[0]['percent']}% of the rows).")
    elif kind == "Box plot" and vnum:
        c1, c2 = st.columns(2)
        bn = c1.selectbox("Numeric column", vnum, key="bx_num")
        bc = c2.selectbox("Group by (optional)", ["(none)"] + vcat, key="bx_cat")
        bdf = vdf[[bn] + ([bc] if bc != "(none)" else [])].dropna().copy()
        if bc == "(none)":
            show_chart(alt.Chart(bdf).mark_boxplot().encode(y=f"{bn}:Q"))
        else:
            bdf[bc] = bdf[bc].astype(str)
            show_chart(alt.Chart(bdf).mark_boxplot().encode(x=f"{bc}:N", y=f"{bn}:Q", color=f"{bc}:N"))
            med = bdf.groupby(bc)[bn].median().round(2)
            st.caption("Insight: median " + bn + " → " + ", ".join(f"{k}: {v}" for k, v in med.items()) + ".")
    elif kind == "Scatter plot" and len(vnum) >= 2:
        c1, c2, c3 = st.columns(3)
        sx = c1.selectbox("X", vnum, key="s_x")
        sy = c2.selectbox("Y", vnum, index=1, key="s_y")
        sc = c3.selectbox("Colour by", ["(none)"] + vcat, key="s_c")
        keep = list(dict.fromkeys([sx, sy] + ([sc] if sc != "(none)" else [])))
        sd_all = vdf[keep].dropna()
        sdf = sd_all.sample(min(len(sd_all), 3000), random_state=0).copy()
        if sc != "(none)":
            sdf[sc] = sdf[sc].astype(str)
        enc = dict(x=alt.X(f"{sx}:Q", scale=alt.Scale(zero=False)), y=alt.Y(f"{sy}:Q", scale=alt.Scale(zero=False)), tooltip=keep)
        if sc != "(none)":
            enc["color"] = f"{sc}:N"
        show_chart(alt.Chart(sdf).mark_circle(opacity=0.5, size=35).encode(**enc).interactive())
        r = vdf[sx].corr(vdf[sy])
        st.caption(f"Insight: Pearson correlation between {sx} and {sy} = {r:.2f} "
                   f"({'strong' if abs(r) > 0.6 else 'moderate' if abs(r) > 0.3 else 'weak'} {'positive' if r > 0 else 'negative'} relationship).")
    elif kind == "Line chart" and len(vnum) >= 2:
        c1, c2, c3 = st.columns(3)
        lx = c1.selectbox("X (ordered)", vnum, key="l_x")
        ly = c2.selectbox("Y (averaged)", [c for c in vnum if c != lx], key="l_y")
        lc = c3.selectbox("Line per group (optional)", ["(none)"] + vcat, key="l_c")
        keep = list(dict.fromkeys([lx, ly] + ([lc] if lc != "(none)" else [])))
        ld = vdf[keep].dropna().copy()
        if ld[lx].nunique() > 30:
            ld[lx] = pd.qcut(ld[lx], 15, duplicates="drop").apply(lambda b: b.mid).astype(float)
        if lc != "(none)":
            ld[lc] = ld[lc].astype(str)
        la = ld.groupby([lx] + ([lc] if lc != "(none)" else []))[ly].mean().reset_index()
        enc = dict(x=f"{lx}:Q", y=alt.Y(f"{ly}:Q", scale=alt.Scale(zero=False), title=f"mean {ly}"), tooltip=list(la.columns))
        if lc != "(none)":
            enc["color"] = f"{lc}:N"
        show_chart(alt.Chart(la).mark_line(point=True).encode(**enc))
        st.caption(f"Insight: correlation between {lx} and the average {ly} = {la[lx].corr(la[ly]):.2f} (the sign shows the trend).")
    elif kind == "Correlation heatmap" and len(vnum) >= 2:
        if len(vnum) > 3:
            k = st.slider("Number of columns", 3, min(25, len(vnum)), min(10, len(vnum)))
        else:
            k = len(vnum)             # 2 or 3 numeric columns: a slider would have min == max, so just use them all
        corr_all = vdf[vnum].corr()
        if target in corr_all.columns:
            top = corr_all[target].abs().sort_values(ascending=False).index[:k]
        else:
            top = corr_all.abs().mean().sort_values(ascending=False).index[:k]
        cm = vdf[list(top)].corr().round(2)
        long = cm.reset_index().melt(id_vars="index", var_name="col2", value_name="corr").rename(columns={"index": "col1"})
        base = alt.Chart(long).encode(x=alt.X("col1:N", title=None), y=alt.Y("col2:N", title=None))
        heat = base.mark_rect().encode(color=alt.Color("corr:Q", scale=alt.Scale(scheme="redblue", domain=[-1, 1])), tooltip=["col1", "col2", "corr"])
        show_chart((heat + base.mark_text(size=10).encode(text="corr:Q")).properties(height=32 * k))
        pairs = cm.where(np.triu(np.ones(cm.shape), k=1).astype(bool)).stack().abs().sort_values(ascending=False)
        if len(pairs):
            a, b = pairs.index[0]
            st.caption(f"Insight: the strongest relationship among these columns is {a} ↔ {b} (r = {cm.loc[a, b]:.2f}).")
    elif kind == "Count plot" and vcat:
        c1, c2, c3 = st.columns(3)
        cc = c1.selectbox("Categorical column", vcat, key="c_col")
        cs = c2.selectbox("Split by (optional)", ["(none)"] + [c for c in vcat if c != cc], key="c_split")
        pct = c3.checkbox("Show as % of each bar", False)
        if cs == "(none)":
            cnt = vdf[cc].astype(str).value_counts().rename_axis("category").reset_index(name="count")
            show_chart(alt.Chart(cnt).mark_bar().encode(x=alt.X("category:N", sort="-y"), y="count:Q", tooltip=["category", "count"]))
            st.caption(f"Insight: '{cnt.iloc[0]['category']}' is the most frequent value ({100 * cnt.iloc[0]['count'] / cnt['count'].sum():.1f}%).")
        else:
            cnt = vdf.groupby([cc, cs], observed=True).size().reset_index(name="count")
            cnt[cc], cnt[cs] = cnt[cc].astype(str), cnt[cs].astype(str)
            show_chart(alt.Chart(cnt).mark_bar().encode(x=f"{cc}:N", y=alt.Y("count:Q", stack="normalize" if pct else True),
                                                  color=f"{cs}:N", tooltip=[cc, cs, "count"]))
    else:
        st.info("This chart needs columns of a type that is not available in the (filtered) data.")
