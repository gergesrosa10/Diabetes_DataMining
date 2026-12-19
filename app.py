"""
Data Analysis & Machine Learning web app (Streamlit)  —  Project 7: Diabetes Prediction.

Works with ANY tabular classification dataset (CSV / Excel): pick the target in the sidebar.
Tabs: Dashboard · Data Explorer · Data Cleaning · EDA · Visualization · Preprocessing ·
      Machine Learning · Prediction · Export & Reports
Run:  streamlit run app.py
The logic lives in core/ (cleaning, stats, preprocessing, models, report); the tabs live in ui/ (one module each);
this file only reads the sidebar / settings, runs the cleaning, and hands the results to the tabs.
"""
import glob
import io
import os
import sys
from types import SimpleNamespace

import pandas as pd
import streamlit as st

# make `core` and `ui` importable wherever the app is started from (streamlit run, AppTest, another working directory)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import cleaning as cl  # noqa: E402
from core import preprocessing as pp  # noqa: E402
from core import stats as stt  # noqa: E402
from ui import tab_cleaning as ui_cleaning  # noqa: E402
from ui import tab_dashboard as ui_dashboard  # noqa: E402
from ui import tab_eda as ui_eda  # noqa: E402
from ui import tab_explorer as ui_explorer  # noqa: E402
from ui import tab_export as ui_export  # noqa: E402
from ui import tab_ml as ui_ml  # noqa: E402
from ui import tab_prediction as ui_prediction  # noqa: E402
from ui import tab_preprocessing as ui_preprocessing  # noqa: E402
from ui import tab_visualization as ui_visualization  # noqa: E402
from ui.common import DATA_DIR, load_data, run_cleaning, run_tests  # noqa: E402

TARGET_HINTS = ["outcome", "target", "label", "class", "diagnosis", "y"]

st.set_page_config(page_title="Data Analysis & ML", layout="wide")
st.title("Data Analysis & Machine Learning: Diabetes Prediction")
st.caption("Project 7 · upload any CSV/Excel table → explore → clean → analyse → visualise → preprocess → train & compare models → predict → export")
st.session_state["_chart_keys"] = {}          # reset the per-run counter used for the chart download buttons

# =====================================================================
# 1) Data source + target
# =====================================================================
st.sidebar.header("1. Data")
samples = sorted(glob.glob(os.path.join(DATA_DIR, "*.csv")))
source = st.sidebar.radio("Data source", (["Bundled sample"] if samples else []) + ["Upload file"], horizontal=True)
sheet = None
if source == "Bundled sample":
    fname = st.sidebar.selectbox("Sample dataset", [os.path.basename(s) for s in samples])
    with open(os.path.join(DATA_DIR, fname), "rb") as fh:
        file_bytes = fh.read()
else:
    up = st.sidebar.file_uploader("CSV or Excel file", type=["csv", "xlsx", "xls"])
    if up is None:
        st.info("Upload a CSV or Excel file from the sidebar to start.")
        st.stop()
    fname, file_bytes = up.name, up.getvalue()
    if fname.lower().endswith((".xlsx", ".xls")):
        sheet = st.sidebar.selectbox("Sheet", pd.ExcelFile(io.BytesIO(file_bytes)).sheet_names)
try:
    raw = load_data(file_bytes, fname, sheet)
except Exception as e:
    st.error(f"Could not read '{fname}': {e}")
    st.stop()
if raw.shape[1] < 2 or len(raw) < 20:
    st.error("The file needs at least 2 columns and 20 rows.")
    st.stop()

st.sidebar.header("2. Target")
hint = [c for c in raw.columns if str(c).lower() in TARGET_HINTS]
target = st.sidebar.selectbox("Target column (what we predict)", list(raw.columns),
                              index=list(raw.columns).index(hint[0]) if hint else len(raw.columns) - 1)

(tab_dash, tab_explore, tab_clean, tab_eda, tab_viz, tab_prep, tab_ml, tab_pred, tab_export) = st.tabs(
    ["Dashboard", "Data Explorer", "Data Cleaning", "EDA", "Visualization", "Preprocessing",
     "Machine Learning", "Prediction", "Export & Reports"])

# =====================================================================
# 2) Cleaning options (sidebar) + rules editor
# =====================================================================
st.sidebar.header("3. Cleaning steps")
drop_dups = st.sidebar.checkbox("Remove duplicate rows", True)
hidden_to_nan = st.sidebar.checkbox("Hidden missing words ('N/A', '?', ...) → NaN", True)
fix_text = st.sidebar.checkbox("Standardise text (spaces, capitalisation)", True)
fix_yesno = st.sidebar.checkbox("Yes/No columns → 1/0", True)
fix_numbers = st.sidebar.checkbox("Convert numbers stored as text", True)
apply_rules = st.sidebar.checkbox("Handle impossible values (rules in Cleaning tab)", True)
raw_numeric = [c for c in raw.columns if pd.api.types.is_numeric_dtype(raw[c]) and c != target]
zero_cols = st.sidebar.multiselect("Columns where 0 really means 'missing'", raw_numeric,
                                   default=cl.suggest_zero_missing(raw.drop(columns=[target])),
                                   help="e.g. a blood pressure or BMI of 0 is not a measurement.")
drop_missing_target = st.sidebar.checkbox("Drop rows with missing target", True)

st.sidebar.subheader("Outliers")
out_method = st.sidebar.selectbox("Detection method", ["IQR", "Z-score"])
out_thr = (st.sidebar.slider("IQR multiplier", 1.0, 3.0, 1.5, 0.5) if out_method == "IQR"
           else st.sidebar.slider("Z-score threshold", 2.0, 4.0, 3.0, 0.5))
out_action = st.sidebar.selectbox("Action", ["Keep (report only)", "Cap (winsorize)", "Set to NaN (then imputed)", "Remove rows"])
out_cols = st.sidebar.multiselect("Columns to check", [c for c in raw.columns if c != target],
                                  default=cl.default_outlier_columns(raw, target))

with tab_clean:
    st.subheader("Impossible-value rules")
    st.caption("A value outside [min, max] becomes NaN (and is filled later). Edit or add rows for your own dataset.")
    lower = {str(c).lower(): c for c in raw.columns}
    rules_default = pd.DataFrame([(lower["age"], 0.0, 120.0)] if "age" in lower and pd.api.types.is_numeric_dtype(raw[lower["age"]]) else [],
                                 columns=["column", "min", "max"])
    rules_df = st.data_editor(
        rules_default, num_rows="dynamic", key="rules_editor",
        column_config={"column": st.column_config.SelectboxColumn("column", options=list(raw.columns)),
                       "min": st.column_config.NumberColumn("min"), "max": st.column_config.NumberColumn("max")})
    drop_rows_cols = st.multiselect("Drop the whole row (instead of NaN) when invalid in:", list(raw.columns), default=[])

rules_t = []
if apply_rules:
    for _, r in rules_df.iterrows():
        if isinstance(r["column"], str) and r["column"]:
            rules_t.append((r["column"], None if pd.isna(r["min"]) else float(r["min"]),
                            None if pd.isna(r["max"]) else float(r["max"])))
rules_t = tuple(rules_t)

# =====================================================================
# 3) Preprocessing options (live in the Preprocessing tab, used by the ML tab)
# =====================================================================
with tab_prep:
    st.subheader("Configure preprocessing")
    st.caption("Everything below is learned from the TRAINING split only (inside one scikit-learn Pipeline), so the test data never leaks.")
    c1, c2, c3 = st.columns(3)
    num_method = c1.selectbox("Missing numeric values", ["Median", "Mean", "Drop rows"],
                              help="Median is robust to outliers/skew, so it is the default. The value is learned from the training rows only.")
    cat_method = c2.selectbox("Missing categorical values", ["Unknown category", "Mode (most frequent)", "Drop rows"])
    scaler = c1.selectbox("Feature scaling", ["StandardScaler", "MinMaxScaler", "None"],
                          help="Needed by KNN and Logistic Regression; trees do not need it.")
    selection = c2.selectbox("Feature selection", pp.SELECTIONS)
    k_feat = c3.slider("Features to keep (k)", 2, 60, 8, disabled=selection == "None")
    c1, c2 = st.columns(2)
    auto_fe = c1.checkbox("Automatic feature engineering", False,
                          help="log of skewed columns + products of the 3 columns most correlated with the target.")
    imbalance = c2.selectbox("Handle class imbalance", pp.IMBALANCE_OPTIONS,
                             help="class_weight re-weights errors; SMOTE creates synthetic minority samples (training data only).")
    enc_method = st.selectbox("Categorical encoding (for the 'Encoded' view and export)",
                              ["Smart (ordered → Label, others → One-Hot)", "Label Encoding (all)", "One-Hot Encoding (all)"])

# =====================================================================
# 4) Run the cleaning pipeline
# =====================================================================
opts = dict(drop_dups=drop_dups, hidden_to_nan=hidden_to_nan, fix_text=fix_text, fix_yesno=fix_yesno,
            fix_numbers=fix_numbers, rules=rules_t, zero_missing_cols=tuple(zero_cols), drop_rows_cols=tuple(drop_rows_cols),
            outlier_cols=tuple(out_cols), outlier_method=out_method, outlier_threshold=out_thr, outlier_action=out_action,
            target=target, drop_missing_target=drop_missing_target)
cleaned, clean_log, out_table = run_cleaning(raw, opts)
num_strategy = "mean" if num_method == "Mean" else "median"      # used inside the model pipeline
filled = cl.handle_missing(cleaned, num_method, cat_method)     # the 'Missing handled' view and the export
cat_candidates = [c for c in filled.columns if cl.is_text(filled[c]) and not str(c).lower().endswith("_id")]
encoded = pp.encode_categorical(filled, enc_method, [c for c in cat_candidates if filled[c].nunique() <= 30])
quality_table, issues, q_score = stt.data_quality_report(raw, target)
roles = stt.column_roles(cleaned)
n_classes = cleaned[target].nunique()
tests = run_tests(cleaned, target) if 2 <= n_classes <= 10 else pd.DataFrame()
insights = stt.make_insights(tests, cleaned, target) if len(tests) else []
prep_summary = (f"Missing numeric: {num_method}; missing categorical: {cat_method}; scaler: {scaler}; "
                f"feature selection: {selection}{f' (k={k_feat})' if selection != 'None' else ''}; "
                f"automatic feature engineering: {auto_fe}; imbalance: {imbalance}. "
                "All learned inside the Pipeline on the training split only.")
num_cols = cleaned.select_dtypes(include="number").columns.tolist()
cat_cols = [c for c in cleaned.columns if roles[c] in ("categorical", "discrete")]

# =====================================================================
# 5) Hand the results to the tabs (one module per tab in ui/)
# =====================================================================
ctx = SimpleNamespace(
    raw=raw, cleaned=cleaned, filled=filled, encoded=encoded, fname=fname, target=target, n_classes=n_classes,
    roles=roles, num_cols=num_cols, tests=tests, insights=insights, issues=issues, q_score=q_score,
    quality_table=quality_table, clean_log=clean_log, out_table=out_table, out_action=out_action,
    prep_summary=prep_summary, num_method=num_method, num_strategy=num_strategy,
    cat_method=cat_method, scaler=scaler, selection=selection, k_feat=k_feat,
    auto_fe=auto_fe, imbalance=imbalance, enc_method=enc_method, hidden_to_nan=hidden_to_nan, fix_text=fix_text,
    fix_yesno=fix_yesno, fix_numbers=fix_numbers, rules_t=rules_t, zero_cols=zero_cols)

for tab, page in [(tab_dash, ui_dashboard), (tab_explore, ui_explorer), (tab_clean, ui_cleaning), (tab_eda, ui_eda),
                  (tab_viz, ui_visualization), (tab_prep, ui_preprocessing), (tab_ml, ui_ml), (tab_pred, ui_prediction),
                  (tab_export, ui_export)]:
    with tab:
        page.render(ctx)
