"""Tab: Machine Learning."""

import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from core import models as md
from core import preprocessing as pp
from ui.common import APP_DIR, show


def render(c):
    """Draw the Machine Learning tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    auto_fe, cat_method, cleaned, imbalance, k_feat, n_classes, num_method, scaler, selection, target = c.auto_fe, c.cat_method, c.cleaned, c.imbalance, c.k_feat, c.n_classes, c.num_method, c.scaler, c.selection, c.target
    num_strategy = c.num_strategy
    st.subheader("Train, compare and evaluate models")
    if n_classes < 2 or n_classes > 10:
        st.error(f"'{target}' has {n_classes} distinct values. Pick a classification target with 2–10 classes in the sidebar.")
    else:
        ids, leak = pp.find_ids_and_leakage(cleaned, target)
        drop_cols = st.multiselect("Columns excluded from the features (IDs and data-leakage columns)",
                                   [c for c in cleaned.columns if c != target], default=list(dict.fromkeys(ids + leak)))
        if leak:
            st.warning("Leakage risk: " + ", ".join(leak) + " are almost identical to the target, so they are excluded by default.")
        c1, c2, c3, c4 = st.columns(4)
        test_size = c1.slider("Test size", 0.1, 0.4, 0.2, 0.05)
        if len(cleaned) > 3000:
            max_rows = c2.slider("Rows used (speed)", 1000, len(cleaned), min(15000, len(cleaned)), 1000)
        else:
            max_rows = len(cleaned)
            c2.write(f"Rows used: all {len(cleaned):,}")
        cv_folds = c3.selectbox("Cross-validation folds", [0, 3, 5], index=2 if len(cleaned) < 5000 else 0,
                                help="0 = skip. Adds a 'CV F1' column: a more stable score than one test split.")
        tune = c4.checkbox("Hyper-parameter tuning (GridSearchCV)", False, help="3-fold grid search per model on the training data (slower).")
        classes_all = md.sort_classes(cleaned[target])
        pos = st.selectbox("Positive class (for precision / recall / ROC)", classes_all,
                           index=classes_all.index("1") if "1" in classes_all else len(classes_all) - 1)
        zoo = md.get_models("None")
        model_names = st.multiselect("Models", list(zoo.keys()), default=[m for m in md.DEFAULT_MODELS if m in zoo])
        st.caption("Single models: Logistic Regression, Decision Tree, KNN. Ensembles: Random Forest (bagging), Gradient Boosting (boosting).")

        if st.button("Train models", type="primary", disabled=not model_names):
            data_ml = cleaned[cleaned[target].notna()]
            if len(data_ml) > max_rows:
                data_ml = data_ml.sample(max_rows, random_state=42)
            Xf = data_ml.drop(columns=[c for c in drop_cols if c in data_ml.columns] + [target])
            prog = st.progress(0.0, text="Training...")
            try:
                res = md.train_models(
                    Xf, data_ml[target], model_names, test_size=test_size, pos=pos, imbalance=imbalance,
                    scaler=scaler, num_strategy=num_strategy,
                    cat_strategy="most_frequent" if cat_method.startswith("Mode") else "constant",
                    selection=selection, k=k_feat, auto_fe=auto_fe, tune=tune, cv_folds=cv_folds,
                    drop_missing_rows=(num_method == "Drop rows" or cat_method == "Drop rows"),
                    progress=lambda f, t: prog.progress(min(f, 1.0), text=t))
                res["target"] = target
                res["excluded"] = drop_cols
                st.session_state["ml"] = res
                st.session_state.pop("ml_importance", None)
            except Exception as e:
                st.error(f"Training failed: {e}")

        res = st.session_state.get("ml")
        if res and res["target"] == target:
            tbl = res["table"]
            st.success(f"Best model (ranked by {res['rank_by']}): **{res['best']}**")
            st.caption("With cross-validation on, models are ranked by their CV score on the training rows; every metric in the table below "
                       "(Accuracy, Precision, Recall, F1, ROC AUC) is measured on the untouched test split."
                       if res["rank_by"] != "F1" else
                       "No cross-validation: models are ranked by the test-split F1 (optimistic: switch on CV for a fairer choice).")
            st.caption(res["settings"] + f", excluded={', '.join(res.get('excluded', [])) or 'none'}")
            fmt = {c: "{:.3f}" for c in tbl.columns if c in ("Accuracy", "Precision", "Recall", "F1", "ROC AUC", "CV F1 (train)")}
            st.dataframe(tbl.style.format(fmt, na_rep="–"))
            mcols = [c for c in ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"] if c in tbl.columns]
            long = tbl.melt(id_vars=["Model", "Type"], value_vars=mcols, var_name="Metric", value_name="Score")
            show(alt.Chart(long).mark_bar().encode(x=alt.X("Model:N", sort=None), xOffset="Metric:N",
                                                   y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])), color="Metric:N",
                                                   tooltip=["Model", "Type", "Metric", alt.Tooltip("Score:Q", format=".3f")]))
            st.write("**Did ensemble learning help?**")
            st.info(md.ensemble_verdict(tbl))
            grp = tbl.assign(Group=np.where(tbl["Type"] == "Single", "Single models", "Ensemble models")) \
                .groupby("Group")[["Accuracy", "F1", "ROC AUC"]].mean().round(3)
            st.dataframe(grp)

            if res["binary"] and res["roc"]:
                st.write(f"**ROC curves** (positive class = {res['pos']})")
                pick = st.multiselect("Models in the ROC plot", list(res["roc"]), default=list(res["roc"])[:4], key="roc_pick")
                if pick:
                    rd = pd.concat([res["roc"][m] for m in pick])
                    auc_map = tbl.set_index("Model")["ROC AUC"]
                    rd["label"] = rd["Model"].map(lambda m: f"{m} (AUC {auc_map[m]:.3f})")
                    line = alt.Chart(rd).mark_line().encode(x=alt.X("fpr:Q", title="False positive rate"), y=alt.Y("tpr:Q", title="True positive rate"),
                                                            color="label:N", tooltip=["label", "fpr", "tpr"])
                    diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color="gray").encode(x="x:Q", y="y:Q")
                    show((line + diag).properties(height=380))

            chosen = st.selectbox("Inspect model", tbl["Model"].tolist(), index=0)
            from sklearn.metrics import classification_report, confusion_matrix
            pred = res["preds"][chosen]
            labels = list(range(len(res["classes"])))
            cm = confusion_matrix(res["y_test"], pred, labels=labels)
            cmdf = pd.DataFrame([{"Actual": res["classes"][i], "Predicted": res["classes"][j], "Count": int(cm[i, j])}
                                 for i in labels for j in labels])
            base = alt.Chart(cmdf).encode(x="Predicted:N", y="Actual:N")
            show((base.mark_rect().encode(color=alt.Color("Count:Q", scale=alt.Scale(scheme="blues")), tooltip=["Actual", "Predicted", "Count"])
                  + base.mark_text(size=16).encode(text="Count:Q")).properties(title=f"Confusion matrix: {chosen}", height=250))
            st.code(classification_report(res["y_test"], pred, target_names=res["classes"], zero_division=0))
            if "Best params" in res["table"] and res["table"]["Best params"].any():
                st.caption("Best hyper-parameters: " + res["table"].set_index("Model").loc[chosen, "Best params"])

            imp = md.model_importance(res["models"][chosen])
            if imp is not None:
                st.write("**Top features (model's own importance)**")
                show(alt.Chart(imp).mark_bar().encode(x="importance:Q", y=alt.Y("feature:N", sort="-x"), tooltip=["feature", "importance"]))
                st.session_state["ml_importance"] = imp
            else:
                st.caption("This model has no built-in feature importance (e.g. KNN). Inspect a tree model or Logistic Regression instead.")
            with st.expander("Interpretation and limitations"):
                st.markdown(
                    "- The best model is chosen by **F1** (cross-validated when CV is on), not accuracy alone, because the classes are imbalanced. Check **Recall** too: it is the share of real positives that are found (a missed patient is the costly mistake here).\n"
                    "- Results come from **one** train/test split; the CV column is a more stable estimate.\n"
                    "- The dataset is small and observational: the model finds associations, not causes, and is **not** a medical diagnosis tool.\n"
                    "- Possible improvements: more data, tuning, better imputation of the many missing values, calibrated probabilities.")
            st.write("**Save the model (preprocessing + model together)**")
            c1, c2 = st.columns(2)
            bundle = md.make_bundle(chosen, res)
            bundle["target"] = target
            c1.download_button("Download model (.joblib)", md.bundle_bytes(bundle), f"model_{chosen.split(' ')[0].lower()}.joblib", "application/octet-stream")
            if c2.button("Also save to models/ folder"):
                os.makedirs(os.path.join(APP_DIR, "models"), exist_ok=True)
                path = os.path.join(APP_DIR, "models", f"model_{chosen.split(' ')[0].lower()}.joblib")
                joblib.dump(bundle, path)
                c2.success(f"Saved: {path}")
        elif res:
            st.info("The trained models are for a different target. Train again for the current target.")
