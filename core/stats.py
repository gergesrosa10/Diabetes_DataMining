"""
Statistics / EDA helpers: column roles, descriptive tables, group-by, statistical tests,
auto-insights and an automatic data-quality report. Pure pandas + scipy.
"""
import numpy as np
import pandas as pd
from scipy import stats as sps

from core.cleaning import is_text, outlier_bounds


def column_roles(df):
    """numeric / discrete (few integer values) / categorical / id / constant for every column."""
    roles = {}
    for c in df.columns:
        s = df[c]
        nun = s.nunique(dropna=True)
        if nun <= 1:
            roles[c] = "constant"
        elif is_text(s):
            roles[c] = "id" if nun > 0.9 * max(len(s.dropna()), 1) and nun > 20 else "categorical"
        elif nun <= 10 and (s.dropna() == s.dropna().round()).all():
            roles[c] = "discrete"
        else:
            roles[c] = "numeric"
    return roles


def describe_numeric(df):
    num = df.select_dtypes(include="number")
    if num.shape[1] == 0:
        return pd.DataFrame()
    d = num.describe().T
    d["median"] = num.median()
    d["mode"] = [num[c].mode().iloc[0] if num[c].notna().any() else np.nan for c in num.columns]
    d["skew"] = num.skew()
    d["missing"] = num.isna().sum()
    cols = ["count", "mean", "median", "mode", "std", "min", "25%", "50%", "75%", "max", "skew", "missing"]
    return d[cols].round(3)


def describe_categorical(df):
    cat = [c for c in df.columns if is_text(df[c])]
    rows = []
    for c in cat:
        s = df[c].dropna()
        vc = s.astype(str).value_counts()
        rows.append({"column": c, "count": len(s), "unique": s.nunique(),
                     "top (mode)": vc.index[0] if len(vc) else None,
                     "top frequency": int(vc.iloc[0]) if len(vc) else 0,
                     "top %": round(100 * vc.iloc[0] / max(len(s), 1), 1) if len(vc) else 0,
                     "missing": int(df[c].isna().sum())})
    return pd.DataFrame(rows)


AGG_FUNCS = {"mean": "mean", "median": "median", "min": "min", "max": "max", "std": "std",
             "count": "count", "sum": "sum"}


def group_aggregate(df, by, value_cols, aggs, bins=None):
    """Group-by & aggregation. `by` may be a numeric column: it is then cut into `bins` quantile groups."""
    d = df.copy()
    key = by
    if pd.api.types.is_numeric_dtype(d[by]) and d[by].nunique() > 10:
        d[by + " (group)"] = pd.qcut(d[by], q=bins or 4, duplicates="drop").astype(str)
        key = by + " (group)"
    g = d.groupby(key, observed=True)[list(value_cols)].agg([AGG_FUNCS[a] for a in aggs])
    g.columns = [f"{c} | {a}" for c, a in g.columns]
    size = d.groupby(key, observed=True).size().rename("rows")
    return pd.concat([size, g], axis=1).reset_index().round(3)


def _cohen_d(a, b):
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / max(na + nb - 2, 1))
    return float((a.mean() - b.mean()) / sp) if sp else 0.0


def target_tests(df, target, alpha=0.05):
    """
    Is each feature related to the target?
      numeric feature, 2 classes -> Welch t-test (+ Cohen's d)
      numeric feature, >2 classes -> one-way ANOVA (+ eta squared)
      categorical / discrete feature -> chi-square test of independence (+ Cramer's V)
    """
    rows = []
    y = df[target]
    classes = [c for c in y.dropna().unique()]
    roles = column_roles(df)
    for c in df.columns:
        if c == target or roles[c] in ("id", "constant"):
            continue
        sub = df[[c, target]].dropna()
        if len(sub) < 10:
            continue
        try:
            if roles[c] == "numeric":
                groups = [sub.loc[sub[target] == k, c].astype(float) for k in classes]
                groups = [g for g in groups if len(g) >= 2]
                if len(groups) == 2:
                    t, p = sps.ttest_ind(groups[0], groups[1], equal_var=False)
                    rows.append((c, "numeric", "Welch t-test", t, p, abs(_cohen_d(groups[0], groups[1])), "Cohen's d"))
                elif len(groups) > 2:
                    f, p = sps.f_oneway(*groups)
                    allv = pd.concat(groups)
                    ssb = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
                    sst = ((allv - allv.mean()) ** 2).sum()
                    rows.append((c, "numeric", "ANOVA", f, p, float(ssb / sst) if sst else 0.0, "eta²"))
            else:
                ct = pd.crosstab(sub[c].astype(str), sub[target].astype(str))
                if ct.shape[0] < 2 or ct.shape[1] < 2:
                    continue
                chi2, p, _, _ = sps.chi2_contingency(ct)
                n = ct.values.sum()
                v = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
                rows.append((c, "categorical", "Chi-square", chi2, p, v, "Cramér's V"))
        except Exception:
            continue
    out = pd.DataFrame(rows, columns=["feature", "type", "test", "statistic", "p_value", "effect_size", "effect measure"])
    if out.empty:
        return out
    out["significant"] = out["p_value"] < alpha
    return out.sort_values("effect_size", ascending=False).reset_index(drop=True)


def _effect_word(measure, v):
    if measure == "Cohen's d":
        return "large" if v >= 0.8 else "medium" if v >= 0.5 else "small" if v >= 0.2 else "negligible"
    if measure == "eta²":
        return "large" if v >= 0.14 else "medium" if v >= 0.06 else "small" if v >= 0.01 else "negligible"
    return "large" if v >= 0.5 else "medium" if v >= 0.3 else "small" if v >= 0.1 else "negligible"


def make_insights(tests, df, target, top=5):
    """Plain-English sentences built from the tests (used in the app and in the report)."""
    if tests is None or tests.empty:
        return []
    out = []
    for _, r in tests[tests["significant"]].head(top).iterrows():
        word = _effect_word(r["effect measure"], r["effect_size"])
        if r["type"] == "numeric":
            means = df.groupby(target)[r["feature"]].mean().round(2)
            parts = ", ".join(f"{k}: {v}" for k, v in means.items())
            out.append(f"**{r['feature']}** differs between {target} groups (mean → {parts}); "
                       f"p = {r['p_value']:.2g}, {word} effect ({r['effect measure']} = {r['effect_size']:.2f}).")
        else:
            out.append(f"**{r['feature']}** is associated with {target} (chi-square p = {r['p_value']:.2g}, "
                       f"{word} effect, Cramér's V = {r['effect_size']:.2f}).")
    if not out:
        out.append("No feature shows a statistically significant relationship with the target at the 5% level.")
    return out


def data_quality_report(df, target=None):
    """Automatic data-quality report -> (per-column table, list of issues, completeness score)."""
    n, m = df.shape
    roles = column_roles(df)
    rows = []
    for c in df.columns:
        s = df[c]
        row = {"column": c, "role": roles[c], "dtype": str(s.dtype), "missing": int(s.isna().sum()),
               "missing %": round(100 * s.isna().mean(), 2), "unique": int(s.nunique()),
               "zeros": int((s == 0).sum()) if pd.api.types.is_numeric_dtype(s) else 0, "outliers (IQR)": 0}
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
            lo, hi = outlier_bounds(s, "IQR", 1.5)
            row["outliers (IQR)"] = int(((s < lo) | (s > hi)).sum())
        rows.append(row)
    table = pd.DataFrame(rows)

    issues = []
    dups = int(df.duplicated().sum())
    if dups:
        issues.append(f"{dups} duplicate rows ({100 * dups / max(n, 1):.1f}%).")
    for _, r in table.iterrows():
        if r["missing %"] >= 30:
            issues.append(f"'{r['column']}' has {r['missing %']}% missing values (consider dropping or careful imputation).")
        elif r["missing"] > 0:
            issues.append(f"'{r['column']}' has {r['missing']} missing values ({r['missing %']}%).")
        if r["role"] == "constant":
            issues.append(f"'{r['column']}' is constant (carries no information).")
        if r["role"] == "id":
            issues.append(f"'{r['column']}' looks like an identifier (should not be used as a feature).")
        if r["zeros"] > 0 and r["role"] == "numeric" and r["zeros"] / max(n, 1) > 0.05:
            issues.append(f"'{r['column']}' has {r['zeros']} zeros ({100 * r['zeros'] / n:.1f}%): check whether 0 really means missing.")
        if r["outliers (IQR)"] / max(n, 1) > 0.05:
            issues.append(f"'{r['column']}' has {r['outliers (IQR)']} IQR outliers ({100 * r['outliers (IQR)'] / n:.1f}%).")
    if target is not None and target in df.columns:
        share = df[target].value_counts(normalize=True)
        if len(share) >= 2 and share.min() < 0.4:
            issues.append(f"Target '{target}' is imbalanced: smallest class = {100 * share.min():.1f}% "
                          "(accuracy alone can be misleading; look at recall/F1/AUC).")
    cells = n * m
    score = round(100 * (1 - (int(df.isna().sum().sum()) + dups * m) / max(cells, 1)), 1)
    return table, issues, score
