# 🚀 AutoML Data Explorer

A no-code AutoML web app. You upload any CSV and it profiles and visualizes the data, detects whether the problem is **classification or regression**, and builds leak-free preprocessing pipelines. It then trains and **cross-validates 5 models**, explains them, and serves live predictions. You can download the best model as a `.joblib` file.

**🔗 Live demo:** https://automl-data-explorer-n4cyw2hmtjcgkzho6xalgs.streamlit.app/
(No CSV at hand? Pick one of the built-in sample datasets.)

## ✨ Features

| Area | What it does |
|---|---|
| **Data** | Upload a CSV or use a sample dataset. Shows KPIs (rows, missing cells, duplicates) and a per-column profile. |
| **Explore** | Interactive Plotly charts: target or class balance (with an imbalance warning), distributions, correlation heatmap and feature-vs-target plots. |
| **Preprocessing** | A `ColumnTransformer` that fills numbers with the median and categories with the most frequent value, scales numbers, one-hot encodes categories and ignores unseen ones. ID-like and constant columns are excluded automatically. |
| **Models** | Classification: Logistic Regression, KNN, Decision Tree, Random Forest, Gradient Boosting. Regression: Ridge, KNN, Decision Tree, Random Forest, Gradient Boosting. |
| **Evaluation** | Stratified k-fold CV on the training set (F1-weighted or R²), plus held-out test metrics: Accuracy, F1, ROC-AUC, or R², MAE, RMSE. |
| **Baseline & overfitting** | Compares the best model with a dummy baseline (most common class or average) and flags models whose training score is far above their CV score. |
| **Summary** | Describes the results in plain English using a fixed template. |
| **Batch prediction** | Upload a CSV of new rows and download it with a prediction column added. |
| **Explainability** | Model-agnostic permutation importance, a confusion matrix, and predicted-vs-actual and residual plots. |
| **Predict & export** | A form with sensible defaults that returns class probabilities. Download the best fitted pipeline (`.joblib`) and the results CSV. |
| **UX** | Responsive layout for desktop and mobile, dark theme, cached training. |

## 🧱 Architecture

```
app.py            Streamlit UI (tabs: Data · Explore · Train & Compare · Insights · Predict)
automl_core.py    Pure-Python ML logic (task detection, pipelines, training, metrics) – unit tested
tests/            pytest suite for the core logic
.streamlit/       Theme and server config
```

Everything, including imputation and encoding, is fitted **inside an sklearn `Pipeline`, on training folds only**. This prevents data leakage, and the downloaded model takes raw rows directly:

```python
import joblib, pandas as pd
model = joblib.load("best_model.joblib")
model.predict(pd.DataFrame([{"Pclass": 1, "Sex": "female", "Age": 29, "Fare": 80, "Embarked": "S"}]))
```

## 🛠 Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
pytest -q          # run the tests
```

## 🧰 Tech stack
Python · Pandas · NumPy · scikit-learn · Plotly · Streamlit · pytest
