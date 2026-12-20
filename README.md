# Diabetes Prediction (Project 7)

Data Mining final project, 2026/2027.

We predict whether a patient has diabetes from eight medical measurements, using the Pima Indians Diabetes dataset (768 patients). The project has two parts:

- `Diabetes_Analysis.ipynb` is the analysis of our own dataset: cleaning, exploring the data, preprocessing, training and tuning the models, and comparing them. All outputs are saved in the notebook, so you can read it without running anything.
- `app.py` is a Streamlit app that does the same steps for any CSV or Excel file with a classification target. You upload a file, choose the target column, and clean, explore, train, predict and export from the browser.

## How to run

You need Python 3.11 or newer (we used 3.12). In the project folder:

```
python -m venv .venv
.venv\Scripts\activate          (on Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501 with the diabetes data already loaded. To use your own data, choose "Upload file" in the sidebar.

To open the notebook, run `jupyter notebook Diabetes_Analysis.ipynb` from the same folder (it reads `data/diabetes.csv`). It also saves the best model to `models/diabetes_model.joblib`, which you can load in the Prediction tab of the app.

## What is in the folder

```
Diabetes_Analysis.ipynb   the analysis of the diabetes data
app.py                    the Streamlit app (settings, cleaning, then one tab per page)
ui/                       the code of each tab
core/cleaning.py          cleaning: duplicates, hidden missing values, outliers, reading files
core/stats.py             statistics, tests, automatic insights, data quality report
core/preprocessing.py     imputing, scaling, encoding, feature selection, SMOTE
core/models.py            the models, tuning, evaluation, saving a model
core/report.py            HTML / PDF / Excel reports
data/                     diabetes.csv and breast_cancer.csv (used to test the app on new data)
tests/                    test_core.py and test_app.py
```

## What we did

In the diabetes data, zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are not real measurements (nobody has a blood pressure of 0), so we treat them as missing values. Insulin is missing for almost half of the patients.

Everything that learns from the data (the imputer, the scaler, the model) sits inside one scikit-learn pipeline, so it is fitted on the training rows only. We kept the outliers, because extreme values are normal in medical data. About 35% of the patients are diabetic, so we gave the diabetic class a higher weight to find more of them.

We trained Logistic Regression, KNN and Decision Tree, plus Random Forest and Gradient Boosting as ensembles, and tuned them with GridSearchCV. Models are ranked by their cross-validated F1 on the training data. The test set has only 154 patients, which is too small to pick a winner from one split.

## Results (diabetes data, test set of 154 patients)

| Model | CV F1 | Accuracy | Recall | F1 | AUC |
|---|---|---|---|---|---|
| Random Forest | 0.706 | 0.727 | 0.759 | 0.661 | 0.817 |
| Logistic Regression | 0.682 | 0.708 | 0.667 | 0.615 | 0.810 |
| Decision Tree | 0.669 | 0.747 | 0.685 | 0.655 | 0.804 |
| Gradient Boosting | 0.644 | 0.721 | 0.519 | 0.566 | 0.816 |
| KNN | 0.632 | 0.740 | 0.556 | 0.600 | 0.807 |

The Random Forest is the best model and finds about three out of four diabetic patients. It is only a little better than Logistic Regression, so the ensemble did not help much here. Glucose is the most important feature by far, then BMI.

The numbers in the app can be different from the notebook if you run it with the default settings, because the notebook uses class weights and tuning. In the app, set "Handle class imbalance" to class_weight and turn on tuning to get the same setup.

## Tests

```
python tests/test_core.py
python tests/test_app.py
```

The second one runs the whole app on the diabetes data and on the breast cancer data, which the app had never seen during development.

## Limits

- Only classification targets work in the app (2 to 10 classes). A numeric target such as a price is rejected with a message.
- If you choose to cap or remove outliers, the limits are computed on all rows before the train/test split, so a little information leaks. The default is to keep them.
- The automatic suggestion of "columns where 0 means missing" only knows the diabetes column names. On other data, choose these columns yourself.
- The data covers women of Pima heritage aged 21 and over. This is a course project and not a medical tool.
