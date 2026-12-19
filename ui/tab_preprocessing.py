"""Tab: Preprocessing (results)."""

import streamlit as st

from core import cleaning as cl


def render(c):
    """Draw the Preprocessing (results) tab. `c` = shared values from app.py (c.raw, c.cleaned, c.target, ...)."""
    auto_fe, cat_method, cleaned, enc_method, encoded, filled, imbalance, k_feat, num_method, scaler, selection = c.auto_fe, c.cat_method, c.cleaned, c.enc_method, c.encoded, c.filled, c.imbalance, c.k_feat, c.num_method, c.scaler, c.selection
    st.write("**Pipeline that will be used for training**")
    steps = ["Impute missing values (" + num_method.lower() + " / " + cat_method.lower() + ")"]
    steps += [f"Scale numeric features ({scaler})"] if scaler != "None" else []
    steps += ["Encode categories (ordered → ordinal, others → one-hot)"]
    steps = (["Automatic feature engineering"] if auto_fe else []) + steps
    steps += [f"Select features: {selection} (k = {k_feat})"] if selection != "None" else []
    steps += ["SMOTE (training rows only)"] if imbalance == "SMOTE" else []
    steps += ["Model"]
    st.markdown(" → ".join(f"`{s}`" for s in steps))
    st.markdown(
        "- **Why impute inside the pipeline?** The fill values are learned from the training rows only.\n"
        "- **Why scale?** KNN and Logistic Regression compare distances/weights, so features must be on one scale.\n"
        "- **Why select features?** Fewer, more informative features → simpler model, less noise, faster training.\n"
        "- **Why SMOTE / class weights?** When one class is rare the model can ignore it and still look accurate.")
    c1, c2 = st.columns(2)
    c1.write("Missing values **before** handling")
    c1.dataframe(cl.missing_table(cleaned))
    c2.write("Missing values **after** handling")
    after = cl.missing_table(filled)
    c2.success("No missing values left") if after.empty else c2.dataframe(after)
    st.write(f"**Encoded view** ({enc_method}): {filled.shape[1]} → {encoded.shape[1]} columns")
    st.dataframe(encoded.head(15))
