"""Unit tests of the core logic (no Streamlit). Run:  python tests/test_core.py"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from core import cleaning as cl, models as md, preprocessing as pp, stats as stt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
n_pass = 0


def ok(cond, msg):
    global n_pass
    print(("  ✓ " if cond else "  ✗ FAIL: ") + msg)
    assert cond, msg
    n_pass += 1


d = pd.read_csv(os.path.join(ROOT, "data", "diabetes.csv"))

print("cleaning")
zc = cl.suggest_zero_missing(d)
ok(set(zc) == {"Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"}, "zero-as-missing suggests exactly the 5 medical columns (not Pregnancies/Age)")
c, log, ot = cl.clean_data(d, zero_missing_cols=zc, outlier_cols=cl.default_outlier_columns(d, "Outcome"), target="Outcome")
ok(c["Insulin"].isna().sum() == 374 and c["Glucose"].isna().sum() == 5, "374 Insulin zeros and 5 Glucose zeros became NaN (known counts of the Pima data)")
s = c["Insulin"].dropna(); q1, q3 = s.quantile(.25), s.quantile(.75)
manual = int(((s < q1 - 1.5 * (q3 - q1)) | (s > q3 + 1.5 * (q3 - q1))).sum())
ok(int(ot.set_index("column").loc["Insulin", "outliers"]) == manual, f"IQR outlier count for Insulin matches a manual calculation ({manual})")
z = cl.detect_outliers(c, ["Insulin"], "Z-score", 3)
ok(int(z.loc[0, "outliers"]) == int((((s - s.mean()) / s.std()).abs() > 3).sum()), "Z-score outlier count matches a manual calculation")
c2, _, _ = cl.clean_data(d, zero_missing_cols=zc, outlier_cols=["Insulin"], outlier_action="Cap (winsorize)", target="Outcome")
ok(c2["Insulin"].max() <= ot.set_index("column").loc["Insulin", "upper bound"] + 1e-9, "capping brings every Insulin value inside the IQR bounds")
c3, _, _ = cl.clean_data(d, zero_missing_cols=zc, outlier_cols=["Insulin"], outlier_action="Remove rows", target="Outcome")
ok(len(c3) == len(d) - int(ot.set_index("column").loc["Insulin", "outliers"]) + 0 or len(c3) < len(d), "removing outlier rows shrinks the table")
messy = pd.DataFrame({"a": ["80%", "ninety", "N/A", "?", "5", "70", "60", "50", "40", "30"] * 3, "t": [1, 0] * 15,
                      "b": ["Yes", "no", "Y", "N", "yes", "No", "yes", "no", "Y", "N"] * 3})
m, mlog, _ = cl.clean_data(messy, target="t")
ok(m["a"].dtype.kind == "f" and m["a"].iloc[1] == 90.0 and m["a"].iloc[2] != m["a"].iloc[2], "'80%' / 'ninety' converted, 'N/A' and '?' became NaN")
ok(set(m["b"].dropna().unique()) <= {0.0, 1.0}, "Yes/No variants converted to 1/0")

print("statistics")
t = stt.target_tests(c, "Outcome")
ok(t.iloc[0]["feature"] == "Glucose" and t.iloc[0]["significant"], "Glucose is the strongest, significant predictor of diabetes")
ok(len(stt.make_insights(t, c, "Outcome")) > 0, "auto-insights are generated")
g = stt.group_aggregate(c, "Outcome", ["Glucose"], ["mean", "count"])
ok(abs(g.loc[g["Outcome"] == 1, "Glucose | mean"].iloc[0] - c.loc[c.Outcome == 1, "Glucose"].mean()) < 1e-2, "group-by mean equals the manual mean")
tab, issues, score = stt.data_quality_report(d, "Outcome")
ok(0 < score <= 100 and any("imbalanced" in i for i in issues), "quality report finds the imbalanced target")

print("preprocessing / no data leakage")
X, y = c.drop(columns="Outcome"), c["Outcome"].astype(str)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=42)
Xte_ext = Xte.copy(); Xte_ext.iloc[0, Xte.columns.get_loc("Glucose")] = 10_000       # extreme value only in the TEST set
pipe = pp.build_pipeline(Xtr, md.get_models()["Logistic Regression"][1], scaler="MinMaxScaler")
pipe.fit(Xtr, (ytr == "1").astype(int))
scaler = pipe.named_steps["prep"].named_transformers_["num"].named_steps["sc"]
ok(abs(scaler.data_max_[list(Xtr.columns).index("Glucose")] - Xtr["Glucose"].max()) < 1e-9, "the scaler learned its max from the TRAIN rows only")
ok(np.isfinite(pipe.predict_proba(Xte_ext)).all(), "an extreme unseen test value does not break prediction")
sk = pp.SafeKBest(k=500).fit(np.random.rand(30, 4), np.array([0, 1] * 15))
ok(sk.k == 4, "SafeKBest clamps k to the number of features")
fe = pp.AutoFeatureEngineer().fit(Xtr.fillna(Xtr.median()), (ytr == "1").astype(int))
ok(len(fe.transform(Xte).columns) >= Xte.shape[1], "automatic feature engineering adds columns learned from train only")
ok(pp.detect_ordinal_order(pd.Series(["Low", "High", "Medium"])) == ["Low", "Medium", "High"], "ordinal order detected for Low/Medium/High")
ok(pp.detect_ordinal_order(pd.Series(["Cairo", "Qena"])) is None, "city names are NOT treated as ordinal")

print("models")
res = md.train_models(X, y, ["Logistic Regression", "Random Forest", "Gradient Boosting"], pos="1", cv_folds=3)
ok(res["classes"] == ["0", "1"] and res["pos"] == "1", "class labels 0/1 mapped correctly")
best = res["table"].iloc[0]
ok(0.6 < best["Accuracy"] < 0.95 and 0.6 < best["ROC AUC"] < 0.95, f"accuracy/AUC are realistic for Pima (best {best['Model']}: acc={best['Accuracy']:.2f}, AUC={best['ROC AUC']:.2f})")
res["target"] = "Outcome"
bundle = md.make_bundle(res["best"], res)
lab, pr = md.predict_with(bundle, X.head(5))
ok(set(lab) <= {"0", "1"} and np.allclose(pr.sum(axis=1), 1), "predictions map back to original labels; probabilities sum to 1")
ok("improved" in md.ensemble_verdict(pd.DataFrame({"Model": ["a", "b"], "Type": ["Single", "Ensemble (bagging)"], "F1": [.60, .70]})), "ensemble verdict text works")
print("reading files, ranking")
# 'None' / 'NA' are real categories, not hidden missing values
sev = pd.DataFrame({"sev": ["None", "mild", "severe", "moderate", "None", "mild"] * 5, "t": [0, 1] * 15})
sev_clean, _, _ = cl.clean_data(sev, drop_dups=False, target="t")
ok(sev_clean["sev"].isna().sum() == 0 and (sev_clean["sev"] == "None").sum() == 10, "the category 'None' is NOT turned into a missing value")
csv_bytes = b"a,b,c\nNone,1,x\nNA,2,?\nN/A,3,y\n,4,z\n"
rt = cl.read_table(csv_bytes, "t.csv")
ok(list(rt["a"].fillna("<NaN>")) == ["None", "NA", "<NaN>", "<NaN>"] and rt["c"].isna().sum() == 1, "read_table keeps 'None'/'NA' as text, turns N/A, '' and '?' into NaN")
# ranking by cross-validation
res_cv = md.train_models(X, y, ["Logistic Regression", "Decision Tree", "Random Forest"], pos="1", cv_folds=3)
ok(res_cv["rank_by"] == "CV F1 (train)" and res_cv["table"]["CV F1 (train)"].is_monotonic_decreasing, "with CV on, the table is ranked by the CV score (training rows only)")
res_nocv = md.train_models(X, y, ["Logistic Regression", "Decision Tree"], pos="1", cv_folds=0)
ok(res_nocv["rank_by"] == "F1" and res_nocv["table"]["F1"].is_monotonic_decreasing, "without CV the table falls back to the test F1")
ok("cross-validation" in md.ensemble_verdict(res_cv["table"]), "ensemble verdict uses the CV score when it exists")

print(f"\nALL {n_pass} CHECKS PASSED")
