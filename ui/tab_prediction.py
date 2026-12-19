"""Tab: Prediction."""

import io

import altair as alt
import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

from core import cleaning as cl
from core import models as md
from ui.common import load_data, show


def render(c):
    """Draw the Prediction tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    fix_numbers, fix_text, fix_yesno, hidden_to_nan, rules_t, target, zero_cols = c.fix_numbers, c.fix_text, c.fix_yesno, c.hidden_to_nan, c.rules_t, c.target, c.zero_cols
    st.subheader("Predict with a trained model")
    res = st.session_state.get("ml")
    src = st.radio("Model source", ["Trained in this session", "Upload a saved model (.joblib)"], horizontal=True)
    bundle = None
    if src.startswith("Trained"):
        if res and res["target"] == target:
            name = st.selectbox("Model", res["table"]["Model"].tolist(), index=0, key="pred_model")
            bundle = md.make_bundle(name, res)
            bundle["target"] = target
        else:
            st.info("Train models in the Machine Learning tab first (or upload a saved model).")
    else:
        upm = st.file_uploader("Saved model", type=["joblib"], key="model_up")
        st.caption("Only load model files you created yourself (joblib files can run code when loaded), "
                   "and with the same scikit-learn version that saved them.")
        if upm is not None:
            try:
                bundle = joblib.load(io.BytesIO(upm.getvalue()))
                if bundle.get("sklearn_version") not in (None, sklearn.__version__):
                    st.warning(f"This model was saved with scikit-learn {bundle['sklearn_version']}, you have {sklearn.__version__}: "
                               "predictions may fail or differ. Re-train and save it again here if they do.")
            except Exception as e:
                st.error(f"Could not load the model: {e}")
    if bundle:
        st.write(f"Model: **{bundle['model_name']}** | target: **{bundle['target']}** | classes: {bundle['classes']}")
        feats, spec = bundle["features"], bundle["spec"]
        st.write("**Single prediction**: fill in the values")
        with st.form("predict_form"):
            cols3 = st.columns(3)
            values = {}
            for i, f in enumerate(feats):
                sp = spec[f]
                with cols3[i % 3]:
                    if sp["type"] == "num":
                        lo, hi = sp["min"], sp["max"]
                        if sp["is_int"]:
                            values[f] = st.number_input(f, min_value=int(lo), max_value=int(hi) if hi > lo else int(lo) + 1,
                                                        value=int(round(sp["median"])), step=1, key=f"in_{f}")
                        else:
                            values[f] = st.number_input(f, min_value=float(lo), max_value=float(hi) if hi > lo else float(lo) + 1.0,
                                                        value=float(sp["median"]), key=f"in_{f}")
                    else:
                        opts = sp["options"]
                        values[f] = st.selectbox(f, opts, index=opts.index(sp["default"]) if sp["default"] in opts else 0, key=f"in_{f}")
            go = st.form_submit_button("Predict", type="primary")
        if go:
            row = pd.DataFrame([values])[feats].replace("Unknown", np.nan)
            labels, proba = md.predict_with(bundle, row)
            st.success(f"Predicted **{bundle['target']}**: **{labels[0]}**")
            if proba is not None:
                pdf = pd.DataFrame({"class": bundle["classes"], "probability": proba[0]})
                show(alt.Chart(pdf).mark_bar().encode(x=alt.X("class:N", title=None), y=alt.Y("probability:Q", scale=alt.Scale(domain=[0, 1])),
                                                      tooltip=["class", alt.Tooltip("probability:Q", format=".3f")]))
        st.write("**Batch prediction**: upload a new CSV/Excel file")
        newf = st.file_uploader("New data", type=["csv", "xlsx", "xls"], key="batch_up")
        if newf is not None:
            try:
                new_raw = load_data(newf.getvalue(), newf.name, None)
                new_clean, _, _ = cl.clean_data(new_raw, drop_dups=False, hidden_to_nan=hidden_to_nan, fix_text=fix_text,
                                                fix_yesno=fix_yesno, fix_numbers=fix_numbers, rules=rules_t,
                                                zero_missing_cols=tuple(zero_cols), drop_missing_target=False)
                miss = [f for f in feats if f not in new_clean.columns]
                if miss:
                    st.warning("Columns missing in the new file (treated as missing values): " + ", ".join(miss))
                Xn = pd.DataFrame({f: new_clean[f] if f in new_clean.columns else np.nan for f in feats})
                labels, proba = md.predict_with(bundle, Xn)
                out = new_clean.copy()
                out["prediction"] = labels
                if proba is not None:
                    for j, cl_name in enumerate(bundle["classes"]):
                        out[f"prob_{cl_name}"] = proba[:, j].round(4)
                st.dataframe(out.head(200))
                st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")
            except Exception as e:
                st.error(f"Could not predict on this file: {e}")
