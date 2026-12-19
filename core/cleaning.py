"""
Data cleaning helpers (pure pandas/numpy: no Streamlit here, so they can be tested alone).

Every function is dataset-independent. The only dataset-specific thing is the list of
*name hints* used to SUGGEST columns where 0 means "missing" (see suggest_zero_missing).
"""
import io
import re

import numpy as np
import pandas as pd

# Words that mean "no value". "none" and "na" are NOT in the list on purpose: they are often real categories
# ("Medication: None", a severity scale none < mild < severe, North America "NA").
HIDDEN_TOKENS = ["missing", "unknown", "unknown_category", "n/a", "null", "nan", "?", "-", ""]
# Used when reading a file. pandas would also turn "None" and "NA" into NaN by default, which destroys real categories.
READ_NA_VALUES = ["", "NaN", "nan", "N/A", "n/a", "NULL", "null", "#N/A", "?"]
YES_NO = {"yes": 1, "y": 1, "true": 1, "t": 1, "1": 1, "no": 0, "n": 0, "false": 0, "f": 0, "0": 0}
WORD_NUMBERS = {"zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
                "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100}
NUM_PATTERN = r"^\s*-?\d+(\.\d+)?\s*(%|[A-Za-z ]{0,12})\s*$"          # 80%, 2.9 GPA, 8 hours, 7

# Medical columns where a value of 0 is physiologically impossible (a blood pressure of 0 is not
# a measurement, it is a missing value). Used only to PRE-SELECT columns; the user can change it.
ZERO_MISSING_HINTS = ["glucose", "bloodpressure", "skinthickness", "insulin", "bmi"]


def read_table(data, name, sheet=None):
    """Read CSV / Excel bytes. Only clear 'no value' markers become NaN ('None' and 'NA' are kept as text)."""
    buf = io.BytesIO(data)
    if str(name).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buf, sheet_name=sheet if sheet is not None else 0,
                             keep_default_na=False, na_values=READ_NA_VALUES)
    return pd.read_csv(buf, low_memory=False, keep_default_na=False, na_values=READ_NA_VALUES)


def is_text(s):
    return not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def to_num(x):
    """'80%' -> 80, '2.9 GPA' -> 2.9, 'ninety' -> 90."""
    if pd.isna(x):
        return np.nan
    t = str(x).strip().lower()
    if t in WORD_NUMBERS:
        return float(WORD_NUMBERS[t])
    m = re.search(r"-?\d+(\.\d+)?", t)
    return float(m.group()) if m else np.nan


def number_like_share(s):
    s = s.dropna().astype(str)
    if len(s) == 0:
        return 0.0
    ok = s.str.match(NUM_PATTERN) | s.str.lower().str.strip().isin(WORD_NUMBERS)
    return float(ok.mean())


def suggest_zero_missing(df):
    """Numeric columns that contain zeros AND whose name looks like a measurement that cannot be 0."""
    out = []
    for c in df.columns:
        key = re.sub(r"[^a-z]", "", str(c).lower())
        if pd.api.types.is_numeric_dtype(df[c]) and (df[c] == 0).any() and any(h in key for h in ZERO_MISSING_HINTS):
            out.append(c)
    return out


def default_outlier_columns(df, target=None):
    """Numeric columns with more than 10 distinct values (binary / small-integer columns are not 'outlier' material)."""
    return [c for c in df.columns if c != target and pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 10]


def outlier_bounds(s, method="IQR", threshold=1.5):
    """Return (lower, upper). IQR: Q1-k*IQR .. Q3+k*IQR.  Z-score: mean -/+ k*std."""
    s = pd.to_numeric(s, errors="coerce").dropna()
    if len(s) < 4:
        return -np.inf, np.inf
    if method == "IQR":
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            return -np.inf, np.inf
        return float(q1 - threshold * iqr), float(q3 + threshold * iqr)
    mu, sd = s.mean(), s.std()
    if not sd or np.isnan(sd):
        return -np.inf, np.inf
    return float(mu - threshold * sd), float(mu + threshold * sd)


def detect_outliers(df, cols, method="IQR", threshold=1.5):
    """Table with the bounds and the number of outliers per column."""
    rows = []
    for c in cols:
        if c not in df.columns or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        lo, hi = outlier_bounds(df[c], method, threshold)
        s = df[c]
        n = int(((s < lo) | (s > hi)).sum())
        rows.append({"column": c, "lower bound": lo, "upper bound": hi, "min": s.min(), "max": s.max(),
                     "outliers": n, "percent": round(100 * n / max(s.notna().sum(), 1), 2)})
    out = pd.DataFrame(rows, columns=["column", "lower bound", "upper bound", "min", "max", "outliers", "percent"])
    return out.sort_values("outliers", ascending=False).reset_index(drop=True)


def clean_data(df, *, drop_dups=True, hidden_to_nan=True, fix_text=True, fix_yesno=True, fix_numbers=True,
               rules=(), zero_missing_cols=(), drop_rows_cols=(),
               outlier_cols=(), outlier_method="IQR", outlier_threshold=1.5, outlier_action="Keep (report only)",
               target=None, drop_missing_target=True):
    """
    Returns (cleaned_df, log, outlier_table).
    Order: duplicates -> hidden NaN words -> text spelling -> yes/no -> numbers stored as text ->
           impossible-value rules -> zeros that mean 'missing' -> outliers -> missing target.
    """
    df = df.copy()
    log = []
    text_cols = lambda: [c for c in df.columns if is_text(df[c])]

    if drop_dups:
        n = int(df.duplicated().sum())
        df = df.drop_duplicates().reset_index(drop=True)
        log.append(f"Removed {n} duplicate rows")

    if hidden_to_nan:
        count = 0
        for c in text_cols():
            s = df[c].astype("string").str.strip()
            mask = s.str.lower().isin(HIDDEN_TOKENS) & s.notna()
            count += int(mask.sum())
            df[c] = s.mask(mask, pd.NA)
        log.append(f"Converted {count} hidden missing values ('missing', 'N/A', '?', ...) to NaN")

    if fix_text:
        changed = []
        for c in text_cols():
            s = df[c].astype("string").str.strip()
            before = s.nunique()
            if before <= 50:
                key = s.str.lower()
                canon = s.groupby(key).agg(lambda x: x.value_counts().idxmax())
                s = key.map(canon)
            df[c] = s
            if s.nunique() < before:
                changed.append(f"{c}: {before}→{s.nunique()} values")
        log.append("Standardised spelling/spaces" + (": " + ", ".join(changed) if changed else " (nothing to change)"))

    if fix_yesno:
        done = []
        for c in text_cols():
            if c == target:
                continue
            vals = set(df[c].dropna().astype(str).str.lower().str.strip().unique())
            if vals and vals <= set(YES_NO) and any(v not in {"0", "1"} for v in vals):
                df[c] = df[c].astype("string").str.lower().str.strip().map(YES_NO).astype(float)
                done.append(c)
        if done:
            log.append("Yes/No → 1/0 in: " + ", ".join(done))

    if fix_numbers:
        for c in text_cols():
            if c != target and number_like_share(df[c]) >= 0.7:
                plain = pd.to_numeric(df[c], errors="coerce")
                hidden_n = int((plain.isna() & df[c].notna()).sum())
                df[c] = df[c].map(to_num).astype(float)
                log.append(f"{c}: converted text to numbers ({hidden_n} values like '80%', '2.9 GPA', 'ninety')")

    for col, lo, hi in rules:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            mask = pd.Series(False, index=df.index)
            if lo is not None:
                mask |= df[col] < lo
            if hi is not None:
                mask |= df[col] > hi
            n = int(mask.sum())
            if n == 0:
                continue
            if col in drop_rows_cols:
                df = df[~mask].reset_index(drop=True)
                log.append(f"{col}: dropped {n} rows outside [{lo}, {hi}]")
            else:
                df.loc[mask, col] = np.nan
                log.append(f"{col}: {n} impossible values (outside [{lo}, {hi}]) set to NaN")

    for c in zero_missing_cols:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            mask = df[c] == 0
            n = int(mask.sum())
            if n:
                df.loc[mask, c] = np.nan
                log.append(f"{c}: {n} zeros treated as missing (a real measurement cannot be 0) → NaN")

    out_table = detect_outliers(df, [c for c in outlier_cols if c != target], outlier_method, outlier_threshold)
    if len(out_table):
        total = int(out_table["outliers"].sum())
        log.append(f"Outlier check ({outlier_method}, threshold {outlier_threshold}): {total} outlier values in "
                   f"{int((out_table['outliers'] > 0).sum())} columns")
        if outlier_action != "Keep (report only)" and total:
            bounds = {r["column"]: (r["lower bound"], r["upper bound"]) for _, r in out_table.iterrows()}
            if outlier_action.startswith("Cap"):
                for c, (lo, hi) in bounds.items():
                    df[c] = df[c].clip(lower=lo, upper=hi)
                log.append("Outliers capped to the bounds (winsorizing; bounds come from ALL rows, i.e. before the train/test split)")
            elif outlier_action.startswith("Set"):
                for c, (lo, hi) in bounds.items():
                    df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan
                log.append("Outliers set to NaN (they are filled later inside the pipeline; bounds come from ALL rows, before the split)")
            elif outlier_action.startswith("Remove"):
                bad = pd.Series(False, index=df.index)
                for c, (lo, hi) in bounds.items():
                    bad |= (df[c] < lo) | (df[c] > hi)
                n = int(bad.sum())
                df = df[~bad].reset_index(drop=True)
                log.append(f"Removed {n} rows that contain an outlier (bounds come from ALL rows, before the split)")

    if drop_missing_target and target is not None and target in df.columns:
        n = int(df[target].isna().sum())
        if n:
            df = df[df[target].notna()].reset_index(drop=True)
            log.append(f"Dropped {n} rows with missing target ({target})")

    return df.reset_index(drop=True), log, out_table


def handle_missing(df, num_method="Median", cat_method="Unknown category"):
    """Fill/drop missing values (used for the 'Missing handled' view and for export)."""
    df = df.copy()
    num_cols = df.select_dtypes(include="number").columns
    cat_cols = [c for c in df.columns if c not in num_cols and not str(c).lower().endswith("_id")]
    if num_method == "Drop rows":
        df = df.dropna(subset=list(num_cols))
    else:
        for c in num_cols:
            if df[c].isna().any():
                df[c] = df[c].fillna(df[c].median() if num_method == "Median" else df[c].mean())
    if cat_method == "Drop rows":
        df = df.dropna(subset=cat_cols)
    else:
        for c in cat_cols:
            if df[c].isna().any():
                fill = "Unknown" if cat_method == "Unknown category" else df[c].mode().iloc[0]
                df[c] = df[c].fillna(fill)
    return df.reset_index(drop=True)


def missing_table(df):
    m = df.isna().sum()
    out = pd.DataFrame({"missing": m, "percent": (m / max(len(df), 1) * 100).round(2)})
    return out[out["missing"] > 0].sort_values("missing", ascending=False)
