"""
The models, training (with optional tuning and cross-validation), evaluation, ROC curves,
the "did the ensemble help?" verdict, and saving a model together with its preprocessing.
"""
import datetime
import io
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from core.preprocessing import build_pipeline, build_spec, feature_names, prep_X

# the four algorithms of the project + Gradient Boosting as a second ensemble
DEFAULT_MODELS = ["Logistic Regression", "Decision Tree", "KNN", "Random Forest", "Gradient Boosting"]


def get_models(imbalance="None", rs=42):
    """name -> (type, estimator). The type is used to compare single models against ensembles."""
    cw = "balanced" if imbalance == "class_weight='balanced'" else None
    return {
        "Logistic Regression": ("Single", LogisticRegression(max_iter=2000, class_weight=cw)),
        "Decision Tree": ("Single", DecisionTreeClassifier(max_depth=5, class_weight=cw, random_state=rs)),
        "KNN": ("Single", KNeighborsClassifier(n_neighbors=15)),
        "Random Forest": ("Ensemble (bagging)", RandomForestClassifier(n_estimators=200, n_jobs=-1, class_weight=cw, random_state=rs)),
        "Gradient Boosting": ("Ensemble (boosting)", GradientBoostingClassifier(random_state=rs)),
    }


# small grids for GridSearchCV ("model__" is the last step of the pipeline)
GRIDS = {
    "Logistic Regression": {"model__C": [0.1, 1, 10]},
    "Decision Tree": {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 5, 10]},
    "KNN": {"model__n_neighbors": [5, 11, 15, 21], "model__weights": ["uniform", "distance"]},
    "Random Forest": {"model__n_estimators": [100, 200], "model__max_depth": [None, 6, 10]},
    "Gradient Boosting": {"model__n_estimators": [100, 200], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3]},
}


def sort_classes(values):
    vals = [str(v) for v in pd.unique(values)]
    try:
        return sorted(vals, key=float)
    except ValueError:
        return sorted(vals)


def train_models(X, y, model_names, *, test_size=0.2, rs=42, pos=None, imbalance="None", scaler="StandardScaler",
                 num_strategy="median", cat_strategy="constant", selection="None", k=10, auto_fe=False,
                 tune=False, cv_folds=0, drop_missing_rows=False, progress=None):
    """
    Train every selected model on the training split and evaluate on the untouched test split.
    Labels are turned into 0..k-1 inside; classes[i] is the original label of code i.
    """
    X = prep_X(X)
    y = y.astype(str)
    if drop_missing_rows:
        keep = X.notna().all(axis=1)
        X, y = X[keep], y[keep]
    classes = sort_classes(y)
    y_idx = pd.Series(pd.Categorical(y, categories=classes).codes, index=y.index)
    pos = pos if pos in classes else classes[-1]
    pos_idx = classes.index(pos)
    binary = len(classes) == 2

    X_tr, X_te, y_tr, y_te = train_test_split(X, y_idx, test_size=test_size, random_state=rs, stratify=y_idx)
    avg = {"average": "binary", "pos_label": pos_idx} if binary else {"average": "weighted"}
    scoring = "f1" if binary else "f1_weighted"
    skf = StratifiedKFold(n_splits=3 if tune else max(cv_folds, 2), shuffle=True, random_state=rs)
    zoo = get_models(imbalance, rs)

    rows, trained, preds, probas, roc = [], {}, {}, {}, {}
    for i, name in enumerate(model_names):
        if progress:
            progress(i / len(model_names), f"Training {name} ...")
        family, clf = zoo[name]
        pipe = build_pipeline(X_tr, clf, scaler=scaler, num_strategy=num_strategy, cat_strategy=cat_strategy,
                              selection=selection, k=k, auto_fe=auto_fe, imbalance=imbalance, rs=rs)
        t0 = time.time()
        best_params, cv_score = "", np.nan
        if tune and name in GRIDS:
            gs = GridSearchCV(pipe, GRIDS[name], cv=skf, scoring=scoring, n_jobs=1).fit(X_tr, y_tr)
            fitted, cv_score = gs.best_estimator_, gs.best_score_
            best_params = ", ".join(f"{p.replace('model__', '')}={v}" for p, v in gs.best_params_.items())
        else:
            fitted = pipe.fit(X_tr, y_tr)
            if cv_folds:
                cv_score = cross_val_score(pipe, X_tr, y_tr, cv=skf, scoring=scoring).mean()
        secs = time.time() - t0
        pred = fitted.predict(X_te)
        proba = fitted.predict_proba(X_te) if hasattr(fitted, "predict_proba") else None
        auc = np.nan
        if proba is not None:
            try:
                auc = (roc_auc_score(y_te, proba[:, pos_idx]) if binary
                       else roc_auc_score(y_te, proba, multi_class="ovr", average="weighted"))
            except ValueError:
                pass
            if binary:
                fpr, tpr, _ = roc_curve(y_te, proba[:, pos_idx], pos_label=pos_idx)
                roc[name] = pd.DataFrame({"fpr": fpr, "tpr": tpr, "Model": name})
        rows.append({"Model": name, "Type": family, "Accuracy": accuracy_score(y_te, pred),
                     "Precision": precision_score(y_te, pred, zero_division=0, **avg),
                     "Recall": recall_score(y_te, pred, zero_division=0, **avg),
                     "F1": f1_score(y_te, pred, zero_division=0, **avg), "ROC AUC": auc,
                     "CV F1 (train)": cv_score, "Train time (s)": round(secs, 1), "Best params": best_params})
        trained[name], preds[name], probas[name] = fitted, pred, proba
    if progress:
        progress(1.0, "Done")

    table = pd.DataFrame(rows)
    # Best model = best cross-validated F1 on the TRAINING rows (more stable than one small test split, and the test
    # split stays untouched). Without cross-validation it falls back to the test F1.
    rank_by = "CV F1 (train)" if (tune or cv_folds) else "F1"
    table = table.sort_values([rank_by, "ROC AUC"], ascending=False).reset_index(drop=True)
    if not (tune or cv_folds):
        table = table.drop(columns=["CV F1 (train)"])
    if not tune:
        table = table.drop(columns=["Best params"])
    return {"table": table, "models": trained, "preds": preds, "probas": probas, "roc": roc,
            "X_test": X_te, "y_test": y_te.values, "classes": classes, "pos": pos, "pos_idx": pos_idx,
            "binary": binary, "features": X.columns.tolist(), "spec": build_spec(X), "best": table.loc[0, "Model"],
            "scoring": scoring, "rank_by": rank_by,
            "settings": (f"rows={len(X):,}, test={test_size}, scaler={scaler}, selection={selection}"
                         f"{'(k=' + str(k) + ')' if selection != 'None' else ''}, auto-FE={auto_fe}, "
                         f"imbalance={imbalance}, tuning={tune}, cv_folds={cv_folds}, "
                         f"missing: num={num_strategy}, cat={cat_strategy}, best chosen by {rank_by}")}


def ensemble_verdict(table, metric=None):
    """Plain-English answer to: did ensemble learning improve the results?
    Uses the cross-validated F1 when the table has it (more reliable), else the test-split F1."""
    metric = metric or ("CV F1 (train)" if "CV F1 (train)" in table.columns else "F1")
    single = table[table["Type"] == "Single"]
    ens = table[table["Type"] != "Single"]
    if single.empty or ens.empty:
        return "Select at least one single model and one ensemble model to compare them."
    bs, be = single.loc[single[metric].idxmax()], ens.loc[ens[metric].idxmax()]
    diff = be[metric] - bs[metric]
    head = (f"Best single model: **{bs['Model']}** ({metric} = {bs[metric]:.3f}). "
            f"Best ensemble: **{be['Model']}** ({metric} = {be[metric]:.3f}).")
    if diff > 0.005:
        verdict = f"Ensemble learning improved {metric} by {diff:.3f}."
    elif diff < -0.005:
        verdict = f"Ensemble learning did **not** improve {metric}: the best single model is better by {-diff:.3f}."
    else:
        verdict = f"The best ensemble and the best single model are practically equal ({metric} difference {diff:+.3f})."
    note = (" (Computed with cross-validation on the training rows.)" if metric != "F1" else
            " (A difference of ~1 point on one test split can be noise: switch on cross-validation to confirm.)")
    return head + " " + verdict + note


def model_importance(pipe, top=15):
    """Built-in importance of the final estimator (trees: feature_importances_, linear: |coef|)."""
    model = pipe.named_steps["model"]
    names = feature_names(pipe)
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_") and model.coef_.shape[0] == 1:
        vals = np.abs(model.coef_[0])
    else:
        return None
    if len(vals) != len(names):
        return None
    return pd.DataFrame({"feature": names, "importance": vals}).nlargest(top, "importance")


def make_bundle(name, res):
    return {"pipeline": res["models"][name], "features": res["features"], "spec": res["spec"],
            "classes": res["classes"], "target": res.get("target"), "positive_class": res["pos"],
            "model_name": name, "sklearn_version": sklearn.__version__, "metrics": res["table"].set_index("Model").loc[name].to_dict(),
            "trained_at": datetime.datetime.now().isoformat(timespec="seconds")}


def bundle_bytes(bundle):
    buf = io.BytesIO()
    joblib.dump(bundle, buf)
    return buf.getvalue()


def predict_with(bundle, X_new):
    """(labels, probabilities); the labels are mapped back to the original class names."""
    pipe = bundle["pipeline"]
    X_new = prep_X(X_new)
    proba = pipe.predict_proba(X_new) if hasattr(pipe, "predict_proba") else None
    return np.array(bundle["classes"])[pipe.predict(X_new)], proba
