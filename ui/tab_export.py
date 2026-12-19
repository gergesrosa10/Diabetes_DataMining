"""Tab: Export & Reports."""

import io

import pandas as pd
import streamlit as st

from core import models as md
from core import report as rp
from core import stats as stt


def render(c):
    """Draw the Export & Reports tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    clean_log, cleaned, encoded, filled, fname, insights, issues, out_table, prep_summary, q_score, quality_table, raw, target, tests = c.clean_log, c.cleaned, c.encoded, c.filled, c.fname, c.insights, c.issues, c.out_table, c.prep_summary, c.q_score, c.quality_table, c.raw, c.target, c.tests
    st.subheader("Export data, reports and models")
    res = st.session_state.get("ml")
    res = res if res and res["target"] == target else None
    ctx = dict(file=fname, target=target, raw_shape=raw.shape, clean_shape=cleaned.shape, quality_score=q_score, issues=issues,
               quality_table=quality_table, clean_log=clean_log, outliers=out_table, describe=stt.describe_numeric(cleaned),
               tests=tests, insights=insights, prep_summary=prep_summary, filled=filled, res=res)
    if res:
        ctx["verdict"] = md.ensemble_verdict(res["table"])
        ctx["importance"] = st.session_state.get("ml_importance")
    st.write("**Data**")
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Cleaned data (CSV)", cleaned.to_csv(index=False).encode("utf-8"), "data_cleaned.csv", "text/csv")
    c2.download_button("Cleaned + missing handled (CSV)", filled.to_csv(index=False).encode("utf-8"), "data_filled.csv", "text/csv")
    c3.download_button("Encoded, ready for ML (CSV)", encoded.to_csv(index=False).encode("utf-8"), "data_encoded.csv", "text/csv")
    try:
        xbuf = io.BytesIO()
        cleaned.to_excel(xbuf, index=False, engine="openpyxl")
        c4.download_button("Cleaned data (Excel)", xbuf.getvalue(), "data_cleaned.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except Exception as e:
        c4.warning(f"Excel export needs openpyxl ({e})")
    st.write("**Reports**")
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Report (HTML)", rp.build_report_html(ctx) if res else rp.build_report_html({**ctx, "res": None}), "report.html", "text/html")
    try:
        c2.download_button("Report (PDF)", rp.build_report_pdf(ctx), "report.pdf", "application/pdf")
    except Exception as e:
        c2.warning(f"PDF report unavailable: {e}")
    try:
        c3.download_button("Results workbook (Excel)", rp.build_excel(ctx), "results.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    except Exception as e:
        c3.warning(f"Excel export needs openpyxl ({e})")
    c4.download_button("Data-quality report (CSV)", quality_table.to_csv(index=False).encode("utf-8"), "data_quality.csv", "text/csv")
    st.download_button("Cleaning log (TXT)", "\n".join(clean_log).encode("utf-8"), "cleaning_log.txt", "text/plain")
    if res:
        st.write("**Models and results**")
        c1, c2, c3 = st.columns(3)
        c1.download_button("Model comparison (CSV)", res["table"].to_csv(index=False).encode("utf-8"), "model_comparison.csv", "text/csv")
        if res["roc"]:
            c2.download_button("ROC curve data (CSV)", pd.concat(res["roc"].values()).to_csv(index=False).encode("utf-8"), "roc_curves.csv", "text/csv")
        b = md.make_bundle(res["best"], res)
        b["target"] = target
        c3.download_button("Best model (.joblib)", md.bundle_bytes(b), "best_model.joblib", "application/octet-stream")
    else:
        st.info("Train models in the Machine Learning tab to export model results and the saved model.")
    st.caption("Charts: every chart has a ⬇ Chart (HTML) button under it, and its own menu (top right) saves PNG / SVG.")
