"""
Preprocessing for the models.

Everything that learns from the data (imputing, scaling, encoding, feature selection, feature
engineering, SMOTE) is a step of one Pipeline, so it is fitted on the training rows only
and nothing leaks from the test rows.
"""
import itertools
from functools import partial

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, StandardScaler

from core.cleaning import is_text

SCALERS = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler}

SELECTIONS = ["None", "SelectKBest (ANOVA F)", "SelectKBest (Mutual information)"]
IMBALANCE_OPTIONS = ["None", "class_weight='balanced'", "SMOTE"]

# text columns whose values all come from one of these lists are treated as ordered (low -> high)
ORDERED_SCALES = [
    ["low", "medium", "high"], ["low", "moderate", "high"], ["poor", "average", "good", "excellent"],
    ["poor", "fair", "good", "excellent"], ["never", "rarely", "sometimes", "often", "always"],
    ["none", "mild", "moderate", "severe"], ["small", "medium", "large"], ["easy", "medium", "hard"],
]


def detect_ordinal_order(series):
    """Values of the column in low -> high order if they match one of ORDERED_SCALES, otherwise None."""
    vals = {str(v).strip(): str(v).strip().lower() for v in series.dropna().unique()}
    vals = {k: v for k, v in vals.items() if v != "unknown"}
    if len(vals) < 2:
        return None
    lower = set(vals.values())
    for scale in ORDERED_SCALES:
        if lower <= set(scale):
            back = {v: k for k, v in vals.items()}
            return [back[s] for s in scale if s in back]
    return None


def prep_X(X):
    """Text columns become object columns with np.nan, everything else becomes numeric."""
    X = X.copy()
    for c in X.columns:
        if is_text(X[c]):
            X[c] = X[c].astype(object).where(X[c].notna(), np.nan)
        else:
            X[c] = pd.to_numeric(X[c], errors="coerce")
    return X


def encode_categorical(df, method, cols):
    """Encoded copy of the table for the 'Encoded' view and the export (the models encode inside their pipeline)."""
    df = df.copy()
    orders = {c: detect_ordinal_order(df[c]) for c in cols}
    ordinal = [c for c in cols if orders[c]]
    nominal = [c for c in cols if not orders[c]]

    def ordered_label(c):
        df[c] = df[c].map({v: i for i, v in enumerate(orders[c])}).fillna(-1).astype(int)   # "Unknown" -> -1

    if method == "Label Encoding (all)":
        for c in cols:
            if orders[c]:
                ordered_label(c)
            else:
                df[c] = df[c].astype("category").cat.codes
    elif method == "One-Hot Encoding (all)":
        df = pd.get_dummies(df, columns=list(cols), dtype=np.uint8)
    else:  # smart: ordinal where there is an order, one-hot for the rest
        for c in ordinal:
            ordered_label(c)
        df = pd.get_dummies(df, columns=nominal, dtype=np.uint8)
    return df


class SafeKBest(SelectKBest):
    """SelectKBest, but k is cut down to the number of columns (one-hot changes that number)."""
    def fit(self, X, y):
        if isinstance(self.k, int):
            self.k = min(self.k, X.shape[1])
        return super().fit(X, y)


class AutoFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Adds new columns, learned from the training data only:
    log1p of skewed non-negative columns, and products of the numeric columns most correlated with the target.
    """
    def __init__(self, n_interactions=3, skew_threshold=1.0):
        self.n_interactions = n_interactions
        self.skew_threshold = skew_threshold

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
        self.log_cols_ = [c for c in num
                          if X[c].nunique() > 10 and X[c].min() >= 0 and abs(X[c].skew()) > self.skew_threshold]
        corr = {}
        if y is not None:
            y = np.asarray(y, dtype=float)
            for c in num:
                v = X[c].fillna(X[c].median()).to_numpy(dtype=float)
                if v.std() > 0 and y.std() > 0:
                    corr[c] = abs(np.corrcoef(v, y)[0, 1])
        best = sorted(corr, key=corr.get, reverse=True)[:self.n_interactions]
        self.pairs_ = list(itertools.combinations(best, 2))
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for c in self.log_cols_:
            X["log_" + c] = np.log1p(X[c].clip(lower=0))
        for a, b in self.pairs_:
            X[f"{a}_x_{b}"] = X[a] * X[b]
        return X


def build_preprocessor(X, scaler="StandardScaler", num_strategy="median", cat_strategy="constant"):
    """Numbers: impute + scale. Text: impute + encode (ordinal if an order is found, otherwise one-hot)."""
    text = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    orders = {c: detect_ordinal_order(X[c]) for c in text}
    ordinal = [c for c in text if orders[c]]
    nominal = [c for c in text if not orders[c]]

    if cat_strategy == "constant":
        cat_imp = SimpleImputer(strategy="constant", fill_value="Unknown")
    else:
        cat_imp = SimpleImputer(strategy="most_frequent")

    num_steps = [("imp", SimpleImputer(strategy=num_strategy))]
    if scaler in SCALERS:
        num_steps.append(("sc", SCALERS[scaler]()))
    parts = [("num", Pipeline(num_steps), make_column_selector(dtype_include=np.number))]

    if ordinal:
        extra = ["Unknown"] if cat_strategy == "constant" else []
        enc = OrdinalEncoder(categories=[orders[c] + extra for c in ordinal],
                             handle_unknown="use_encoded_value", unknown_value=-1)
        parts.append(("ord", Pipeline([("imp", cat_imp), ("enc", enc)]), ordinal))
    if nominal:
        enc = OneHotEncoder(handle_unknown="ignore")
        parts.append(("nom", Pipeline([("imp", cat_imp), ("enc", enc)]), nominal))
    return ColumnTransformer(parts, remainder="drop", sparse_threshold=0)


def build_pipeline(X, clf, *, scaler="StandardScaler", num_strategy="median", cat_strategy="constant",
                   selection="None", k=10, auto_fe=False, imbalance="None", rs=42):
    """feature engineering -> preprocessing -> feature selection -> SMOTE -> model"""
    steps = []
    if auto_fe:
        steps.append(("fe", AutoFeatureEngineer()))
    steps.append(("prep", build_preprocessor(X, scaler, num_strategy, cat_strategy)))

    if selection == "SelectKBest (ANOVA F)":
        steps.append(("select", SafeKBest(f_classif, k=k)))
    elif selection == "SelectKBest (Mutual information)":
        steps.append(("select", SafeKBest(partial(mutual_info_classif, random_state=rs), k=k)))

    if imbalance == "SMOTE":
        steps.append(("smote", SMOTE(random_state=rs)))
    steps.append(("model", clf))
    return ImbPipeline(steps) if imbalance == "SMOTE" else Pipeline(steps)


def feature_names(pipe):
    """Names of the columns the model really gets (after encoding and selection)."""
    names = [n.split("__", 1)[-1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    if "select" in pipe.named_steps:
        keep = pipe.named_steps["select"].get_support()
        names = [n for n, k in zip(names, keep) if k]
    return names


def find_ids_and_leakage(df, target, thr=0.9):
    """Text columns that look like IDs, and numeric columns almost identical to the target (|corr| > thr)."""
    ids = [c for c in df.columns if c != target and is_text(df[c]) and df[c].nunique() > 0.9 * len(df)]
    leak = []
    sample = df.sample(min(len(df), 20000), random_state=0)
    codes = pd.factorize(sample[target])[0]
    for c in sample.select_dtypes(include="number").columns:
        if c != target and sample[c].notna().sum() > 10 and np.nanstd(sample[c]) > 0:
            r = np.corrcoef(sample[c].fillna(sample[c].median()), codes)[0, 1]
            if abs(r) > thr:
                leak.append(c)
    return ids, leak


def build_spec(X):
    """What the prediction form needs to know about each feature (range / options / default)."""
    spec = {}
    for c in X.columns:
        s = X[c].dropna()
        if pd.api.types.is_numeric_dtype(X[c]):
            spec[c] = {"type": "num", "min": float(s.min()), "max": float(s.max()), "median": float(s.median()),
                       "is_int": bool(len(s) and (s == s.round()).all())}
        else:
            vals = sorted(s.astype(str).unique().tolist())
            spec[c] = {"type": "cat", "options": vals + ["Unknown"],
                       "default": s.astype(str).mode().iloc[0] if len(s) else "Unknown"}
    return spec
