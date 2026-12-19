"""Reports and exports: HTML report, PDF report (fpdf2, optional) and an Excel workbook."""
import datetime
import io

import pandas as pd
from sklearn.metrics import classification_report

try:
    from fpdf import FPDF
    HAS_FPDF = True
except Exception:                      # pragma: no cover
    HAS_FPDF = False


def _esc(t):
    return str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _md(t):                            # **bold** -> <b>bold</b> for the HTML report
    out, bold = [], False
    for part in str(t).split("**"):
        out.append(("<b>" if bold else "") + _esc(part) + ("</b>" if bold else ""))
        bold = not bold
    return "".join(out)


def _class_report(ctx):
    res = ctx.get("res")
    if not res:
        return ""
    names = res["classes"]
    return classification_report(res["y_test"], res["preds"][res["best"]], target_names=names, zero_division=0)


def build_report_html(ctx):
    res = ctx.get("res")
    h = ["<html><head><meta charset='utf-8'><title>Data analysis & ML report</title>",
         "<style>body{font-family:Arial;margin:30px;max-width:1000px}table{border-collapse:collapse}"
         "td,th{border:1px solid #ccc;padding:4px 8px;font-size:13px}h2{margin-top:30px}</style></head><body>",
         "<h1>Data analysis & Machine Learning report</h1>",
         f"<p>Generated: {datetime.datetime.now():%Y-%m-%d %H:%M} | File: {_esc(ctx['file'])} | Target: {_esc(ctx['target'])}</p>",
         "<h2>1. Dataset</h2>",
         f"<p>Raw: {ctx['raw_shape'][0]:,} rows × {ctx['raw_shape'][1]} columns. After cleaning: {ctx['clean_shape'][0]:,} rows. "
         f"Completeness score of the raw data: {ctx['quality_score']}%.</p>",
         "<h3>Data-quality issues found</h3><ul>" + "".join(f"<li>{_esc(i)}</li>" for i in ctx["issues"]) + "</ul>",
         "<h2>2. Cleaning steps</h2><ul>" + "".join(f"<li>{_esc(l)}</li>" for l in ctx["clean_log"]) + "</ul>"]
    if ctx.get("outliers") is not None and len(ctx["outliers"]):
        h += ["<h3>Outliers</h3>", ctx["outliers"].round(2).to_html(index=False)]
    h += ["<h2>3. Exploratory analysis</h2>", ctx["describe"].to_html() if ctx.get("describe") is not None else ""]
    if ctx.get("insights"):
        h += ["<h3>Statistical findings</h3><ul>" + "".join(f"<li>{_md(i)}</li>" for i in ctx["insights"]) + "</ul>"]
    if ctx.get("tests") is not None and len(ctx["tests"]):
        h += [ctx["tests"].round(4).to_html(index=False)]
    h += [f"<h2>4. Preprocessing</h2><p>{_esc(ctx['prep_summary'])}</p>"]
    if res:
        h += ["<h2>5. Model comparison</h2>", f"<p>{_esc(res['settings'])}</p>", res["table"].round(3).to_html(index=False),
              f"<p><b>Best model (ranked by {_esc(res.get('rank_by', 'F1'))}):</b> {_esc(res['best'])}</p>",
              f"<p>{_md(ctx['verdict'])}</p>", "<pre>" + _esc(_class_report(ctx)) + "</pre>"]
        if ctx.get("importance") is not None:
            h += ["<h3>Top features</h3>", ctx["importance"].round(4).to_html(index=False)]
    h.append("</body></html>")
    return "\n".join(h)


def _latin(t):
    return str(t).replace("**", "").replace("→", "->").replace("²", "2").replace("é", "e").encode("latin-1", "replace").decode("latin-1")


def build_report_pdf(ctx):
    """Simple text+table PDF report (bonus). Returns bytes."""
    if not HAS_FPDF:
        raise RuntimeError("PDF export needs: pip install fpdf2")
    res = ctx.get("res")
    pdf = FPDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()

    def h(text, size=14):
        pdf.set_font("Helvetica", "B", size)
        pdf.multi_cell(0, 8, _latin(text), new_x="LMARGIN", new_y="NEXT")

    def p(text, size=10):
        pdf.set_font("Helvetica", "", size)
        pdf.multi_cell(0, 5.5, _latin(text), new_x="LMARGIN", new_y="NEXT")

    def table(df, widths=None, size=8):
        cols = list(df.columns)
        widths = widths or [190 / len(cols)] * len(cols)
        pdf.set_font("Helvetica", "B", size)
        for c, w in zip(cols, widths):
            pdf.cell(w, 6, _latin(c)[:18], border=1)
        pdf.ln()
        pdf.set_font("Helvetica", "", size)
        for _, r in df.iterrows():
            for v, w in zip(r.values, widths):
                v = f"{v:.3f}" if isinstance(v, float) else str(v)
                pdf.cell(w, 6, _latin(v)[:22], border=1)
            pdf.ln()
        pdf.ln(2)

    h("Data analysis & Machine Learning report", 16)
    p(f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} | File: {ctx['file']} | Target: {ctx['target']}")
    h("1. Dataset")
    p(f"Raw: {ctx['raw_shape'][0]:,} rows x {ctx['raw_shape'][1]} columns. After cleaning: {ctx['clean_shape'][0]:,} rows. "
      f"Completeness score (raw): {ctx['quality_score']}%.")
    for i in ctx["issues"]:
        p("- " + i)
    h("2. Cleaning steps")
    for l in ctx["clean_log"]:
        p("- " + l)
    if ctx.get("insights"):
        h("3. Statistical findings")
        for i in ctx["insights"]:
            p("- " + i)
    h("4. Preprocessing")
    p(ctx["prep_summary"])
    if res:
        h("5. Model comparison")
        p(res["settings"])
        cols = [c for c in ["Model", "Accuracy", "Precision", "Recall", "F1", "ROC AUC"] if c in res["table"].columns]
        table(res["table"][cols].round(3), [62, 25, 25, 25, 25, 25])
        p(f"Best model (ranked by {res.get('rank_by', 'F1')}): {res['best']}")
        p(ctx["verdict"])
        pdf.set_font("Courier", "", 8)
        pdf.multi_cell(0, 4, _latin(_class_report(ctx)), new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


def build_excel(ctx):
    res = ctx.get("res")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        pd.DataFrame({"step": ctx["clean_log"]}).to_excel(xw, sheet_name="Cleaning log", index=False)
        pd.DataFrame({"issue": ctx["issues"]}).to_excel(xw, sheet_name="Quality issues", index=False)
        if ctx.get("quality_table") is not None:
            ctx["quality_table"].to_excel(xw, sheet_name="Quality report", index=False)
        if ctx.get("outliers") is not None and len(ctx["outliers"]):
            ctx["outliers"].to_excel(xw, sheet_name="Outliers", index=False)
        if ctx.get("tests") is not None and len(ctx["tests"]):
            ctx["tests"].to_excel(xw, sheet_name="Statistical tests", index=False)
        if res:
            res["table"].to_excel(xw, sheet_name="Model comparison", index=False)
            if ctx.get("importance") is not None:
                ctx["importance"].to_excel(xw, sheet_name="Feature importance", index=False)
        ctx["filled"].head(1000).to_excel(xw, sheet_name="Cleaned sample (1000)", index=False)
    return buf.getvalue()
