"""
End-to-end test of the Streamlit app (headless, via streamlit.testing.AppTest).
Runs the app on BOTH bundled datasets (diabetes = development data, breast_cancer = a NEW dataset the app
was not built for), opens every chart type, trains models, predicts and builds the reports.
Run:  python tests/test_app.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ["PYTHONPATH"] = sys.path[0] + os.pathsep + os.environ.get("PYTHONPATH", "")
import warnings

warnings.filterwarnings("ignore")
from streamlit.testing.v1 import AppTest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(ROOT, "app.py")
KINDS = ["Histogram", "Bar chart", "Pie chart", "Box plot", "Scatter plot", "Line chart", "Correlation heatmap", "Count plot"]
failures = []


def check(at, where):
    errs = [e.value[:300] for e in at.exception]
    if errs:
        failures.append((where, errs))
        print(f"   ✗ {where}: {errs}")
    return not errs


def sel(at, label):
    return [s for s in at.selectbox if s.label == label][0]


def run(dataset, target_expected):
    print(f"\n=== {dataset} ===")
    at = AppTest.from_file(APP, default_timeout=300).run()
    sel(at, "Sample dataset").set_value(dataset)
    at.run()
    ok = check(at, "load")
    print("   tabs:", [t.label for t in at.tabs])
    print("   target picked automatically:", sel(at, "Target column (what we predict)").value, "(expected", target_expected + ")")
    for k in KINDS:
        sel(at, "Chart type").set_value(k)
        at.run()
        check(at, f"chart '{k}'")
    print("   all 8 chart types rendered")
    # train: defaults, then a heavier configuration
    for label, setup in [("default models", lambda a: None),
                         ("tuning + SMOTE + feature selection + auto-FE + MinMax", lambda a: (
                             a.checkbox([c for c in a.checkbox if c.label.startswith("Hyper-parameter")][0].key).set_value(True),
                             sel(a, "Handle class imbalance").set_value("SMOTE"),
                             sel(a, "Feature selection").set_value("SelectKBest (ANOVA F)"),
                             sel(a, "Feature scaling").set_value("MinMaxScaler"),
                             a.checkbox([c for c in a.checkbox if c.label.startswith("Automatic feature")][0].key).set_value(True)))]:
        if setup:
            setup(at)
        at.run()
        btn = [b for b in at.button if b.label == "Train models"][0]
        btn.click()
        at.run()
        if check(at, f"train ({label})") and "ml" in at.session_state:
            r = at.session_state["ml"]
            print(f"   trained ({label}): best={r['best']}  F1={r['table'].iloc[0]['F1']:.3f}  AUC={r['table'].iloc[0]['ROC AUC']:.3f}  models={len(r['table'])}")
        else:
            print("   ✗ no model results; errors shown:", [e.value[:200] for e in at.error])
    # chart download buttons exist (explicit "download visualizations" feature)
    n_dl = len([d for d in at.get("download_button") if "Chart" in str(d.proto.label)])
    print(f"   chart download buttons on the page: {n_dl}")
    if n_dl == 0:
        failures.append(("chart downloads", ["no 'Chart' download button found"]))
    # prediction form
    for b in at.button:
        if b.label == "Predict":
            b.click()
            at.run()
            check(at, "single prediction")
            print("   single prediction:", [s.value for s in at.success][-1:])
            break
    return ok


run("diabetes.csv", "Outcome")
run("breast_cancer.csv", "diagnosis")
print("\nFAILURES:", failures if failures else "none")
sys.exit(1 if failures else 0)
