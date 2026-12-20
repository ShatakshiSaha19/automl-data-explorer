"""Core AutoML logic: task detection, preprocessing pipelines, model training/evaluation.

Kept separate from the Streamlit UI so it can be unit-tested.
"""
from __future__ import annotations

import io
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.inspection import permutation_importance

RANDOM_STATE = 42
OVERFIT_GAP = 0.10  # warn when the training score beats the CV score by more than this


def read_csv(raw: bytes) -> pd.DataFrame:
    """Read a CSV, coping with Excel encodings and semicolon/tab/pipe separators."""
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] == 1:
        for sep in (";", "\t", "|"):
            if sep in str(df.columns[0]):
                df = pd.read_csv(io.StringIO(text), sep=sep)
                break
    return df.replace([np.inf, -np.inf], np.nan)  # infinite values are treated as missing


def _mostly_unique_text(y: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(y) and y.nunique() > 0.5 * max(y.count(), 1)


def default_target(df: pd.DataFrame) -> str:
    """Pick the last column that could sensibly be predicted (not constant, an ID or a date)."""
    for c in reversed(df.columns):
        if df[c].nunique() >= 2 and not _mostly_unique_text(df[c]):
            return c
    return df.columns[-1]


def check_target(y: pd.Series, task: str) -> str | None:
    """Return a plain-English problem with the target column, or None if it is usable."""
    if y.count() < 10:
        return f"'{y.name}' has only {y.count()} filled-in rows. At least 10 are needed to train a model."
    if y.nunique() < 2:
        return f"Every row of '{y.name}' has the same value, so there is nothing to predict."
    if task == "regression" and (not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y)):
        return f"Regression needs a numeric target, but '{y.name}' contains text."
    if task == "classification" and _mostly_unique_text(y):
        return f"Almost every value in '{y.name}' is different, so it looks like an ID, date or free text."
    if task == "classification" and y.value_counts().iloc[1] < 2:
        return f"'{y.name}' needs at least two classes with 2 or more rows each."
    return None


def detect_task(y: pd.Series) -> str:
    """Return 'classification' or 'regression' based on the target column."""
    if not pd.api.types.is_numeric_dtype(y) or pd.api.types.is_bool_dtype(y):
        return "classification"
    if pd.api.types.is_float_dtype(y) and not np.allclose(y.dropna() % 1, 0):
        return "regression"
    return "classification" if y.nunique() <= 20 else "regression"


def suggest_drop_columns(X: pd.DataFrame) -> list[str]:
    """ID-like columns (almost all unique text / integer IDs) add noise, not signal."""
    drops = []
    n = len(X)
    for c in X.columns:
        nunique = X[c].nunique()
        if n > 20 and nunique >= 0.95 * n and (not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_integer_dtype(X[c])):
            drops.append(c)
        elif X[c].nunique() <= 1:
            drops.append(c)
    return drops


def text_columns_to_str(X: pd.DataFrame) -> pd.DataFrame:
    """Store every non-numeric column as plain text, so training and prediction see the same values."""
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]) or pd.api.types.is_bool_dtype(X[c]):
            X[c] = pd.Series([str(v) if pd.notna(v) else np.nan for v in X[c]], index=X.index, dtype=object)
    return X


def build_preprocessor(X: pd.DataFrame, scale: bool = True) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=np.number).columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=25, sparse_output=False)),
    ]
    return ColumnTransformer(
        [("num", Pipeline(num_steps), num_cols), ("cat", Pipeline(cat_steps), cat_cols)],
        remainder="drop",
    )


def get_models(task: str) -> dict:
    if task == "classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "K-Nearest Neighbors": KNeighborsClassifier(),
            "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=RANDOM_STATE),
            "Random Forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
            "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        }
    return {
        "Ridge Regression": Ridge(),
        "K-Nearest Neighbors": KNeighborsRegressor(),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }


def train_and_evaluate(
    df: pd.DataFrame,
    target: str,
    task: str,
    drop_cols: list[str],
    model_names: list[str],
    test_size: float = 0.2,
    cv_folds: int = 5,
    scale: bool = True,
) -> dict:
    """Train every selected model as a full sklearn Pipeline and score it.

    Rows with a missing target are dropped; missing feature values are imputed
    *inside* the pipeline so no information leaks from the test set.
    """
    data = df.dropna(subset=[target]).copy()
    X = text_columns_to_str(data.drop(columns=[target] + list(drop_cols)))
    y = data[target]
    if task == "classification":
        y = y.astype(str)

    stratify = None
    if task == "classification" and y.value_counts().min() >= 2:
        stratify = y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=stratify
    )

    if task == "classification":
        min_class = y_train.value_counts().min()
        folds = max(2, min(cv_folds, int(min_class)))
        cv = StratifiedKFold(folds, shuffle=True, random_state=RANDOM_STATE)
        cv_metric = "f1_weighted"
    else:
        cv = KFold(cv_folds, shuffle=True, random_state=RANDOM_STATE)
        cv_metric = "r2"

    all_models = get_models(task)
    rows, fitted, errors = [], {}, {}
    for name in model_names:
        pipe = Pipeline([("prep", build_preprocessor(X, scale)), ("model", all_models[name])])
        try:
            t0 = time.perf_counter()
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=cv_metric, n_jobs=-1)
            pipe.fit(X_train, y_train)
            elapsed = time.perf_counter() - t0
            pred = pipe.predict(X_test)
            row = {"Model": name}
            if task == "classification":
                row["Accuracy"] = accuracy_score(y_test, pred)
                row["F1 (weighted)"] = f1_score(y_test, pred, average="weighted", zero_division=0)
                row["ROC-AUC"] = _roc_auc(pipe, X_test, y_test)
                row["CV F1 (mean)"] = cv_scores.mean()
            else:
                row["R²"] = r2_score(y_test, pred)
                row["MAE"] = mean_absolute_error(y_test, pred)
                row["RMSE"] = float(np.sqrt(mean_squared_error(y_test, pred)))
                row["CV R² (mean)"] = cv_scores.mean()
            row["CV std"] = cv_scores.std()
            train_pred = pipe.predict(X_train)
            row["Train score"] = (
                f1_score(y_train, train_pred, average="weighted", zero_division=0)
                if task == "classification" else r2_score(y_train, train_pred)
            )
            row["Train time (s)"] = elapsed
            rows.append(row)
            fitted[name] = pipe
        except Exception as e:  # keep going if one model fails
            errors[name] = str(e)

    results = pd.DataFrame(rows)
    rank_col = "CV F1 (mean)" if task == "classification" else "CV R² (mean)"
    if not results.empty:
        results = results.sort_values(rank_col, ascending=False).reset_index(drop=True)
    return {
        "results": results,
        "rank_col": rank_col,
        "models": fitted,
        "errors": errors,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "features": X.columns.tolist(),
        "best": results.iloc[0]["Model"] if not results.empty else None,
        "baseline": baseline_scores(X_train, y_train, X_test, y_test, task),
    }


def baseline_scores(X_train, y_train, X_test, y_test, task: str) -> dict:
    """Score a 'dummy' that ignores the features: most common class, or the average value."""
    if task == "classification":
        pred = DummyClassifier(strategy="most_frequent").fit(X_train, y_train).predict(X_test)
        return {"Accuracy": accuracy_score(y_test, pred),
                "F1 (weighted)": f1_score(y_test, pred, average="weighted", zero_division=0)}
    pred = DummyRegressor(strategy="mean").fit(X_train, y_train).predict(X_test)
    return {"R²": r2_score(y_test, pred), "MAE": mean_absolute_error(y_test, pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, pred)))}


def is_overfitting(row, rank_col: str) -> bool:
    return bool(row["Train score"] - row[rank_col] > OVERFIT_GAP)


def summarize(out: dict, target: str, task: str, top_features: list[str]) -> str:
    """Describe the results in plain English using a fixed template (no AI involved)."""
    row, base = out["results"].iloc[0], out["baseline"]
    if task == "classification":
        better = row["F1 (weighted)"] > base["F1 (weighted)"]
        text = (f"{out['best']} is the best model for predicting {target}. On unseen data it is right "
                f"{row['Accuracy']:.0%} of the time, with an F1 of {row['F1 (weighted)']:.2f}. Always guessing the most "
                f"common class gives {base['Accuracy']:.0%} accuracy and an F1 of {base['F1 (weighted)']:.2f}.")
    else:
        better = row["RMSE"] < base["RMSE"]
        text = (f"{out['best']} is the best model for predicting {target}. On unseen data its predictions are off by "
                f"{row['MAE']:,.2f} on average. Always guessing the average value is off by {base['MAE']:,.2f}.")
    text += " The model beats the baseline." if better else " The model does not beat the baseline, so don't rely on it."
    if top_features:
        text += f" It relies most on: {', '.join(top_features)}."
    if is_overfitting(row, out["rank_col"]):
        text += " It scores much higher on its training data than in cross-validation, so it may be overfitting."
    return text


def predict_batch(pipe, new_df: pd.DataFrame, X_train: pd.DataFrame, target: str, task: str) -> pd.DataFrame:
    """Predict every row of a new file. Extra columns are kept in the output but not used."""
    features = X_train.columns.tolist()
    missing = [c for c in features if c not in new_df.columns]
    if missing:
        raise ValueError(f"These columns are missing from the file: {', '.join(missing)}")
    if new_df.empty:
        raise ValueError("The file has no rows.")
    X = new_df[features].copy()
    for c in features:
        if pd.api.types.is_numeric_dtype(X_train[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")  # bad numbers become missing, then get imputed
        else:
            X[c] = pd.Series([str(v) if pd.notna(v) else np.nan for v in X[c]], index=X.index, dtype=object)
    result = new_df.copy()
    result[f"Predicted {target}"] = pipe.predict(X)
    if task == "classification" and hasattr(pipe, "predict_proba"):
        result["Confidence"] = pipe.predict_proba(X).max(axis=1).round(3)
    return result


def _roc_auc(pipe, X_test, y_test):
    if not hasattr(pipe, "predict_proba"):
        return np.nan
    try:
        proba = pipe.predict_proba(X_test)
        classes = pipe.classes_
        if len(classes) == 2:
            return roc_auc_score((y_test == classes[1]).astype(int), proba[:, 1])
        return roc_auc_score(y_test, proba, multi_class="ovr", labels=classes)
    except Exception:
        return np.nan


def feature_importance(pipe, X_test, y_test, task: str, max_rows: int = 1000) -> pd.DataFrame:
    """Model-agnostic permutation importance on the original (un-encoded) columns."""
    if len(X_test) > max_rows:
        X_test = X_test.sample(max_rows, random_state=RANDOM_STATE)
        y_test = y_test.loc[X_test.index]
    scoring = "f1_weighted" if task == "classification" else "r2"
    r = permutation_importance(pipe, X_test, y_test, n_repeats=5, random_state=RANDOM_STATE, scoring=scoring)
    return (
        pd.DataFrame({"Feature": X_test.columns, "Importance": r.importances_mean, "Std": r.importances_std})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )


def confusion(pipe, X_test, y_test):
    labels = list(pipe.classes_)
    return confusion_matrix(y_test, pipe.predict(X_test), labels=labels), labels


def model_bytes(pipe) -> bytes:
    buf = io.BytesIO()
    joblib.dump(pipe, buf)
    return buf.getvalue()
