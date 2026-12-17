import numpy as np
import pandas as pd
from sklearn import datasets

import automl_core as core


def _mixed_df(n=200):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "id": np.arange(n),
        "age": rng.normal(40, 10, n),
        "city": rng.choice(["A", "B", "C"], n),
        "income": rng.normal(50, 15, n),
    })
    df["label"] = np.where(df["age"] + rng.normal(0, 5, n) > 40, "yes", "no")
    df.loc[::7, "age"] = np.nan
    df.loc[::11, "city"] = np.nan
    return df


def test_detect_task():
    assert core.detect_task(pd.Series(["a", "b"])) == "classification"
    assert core.detect_task(pd.Series([0, 1, 1, 0])) == "classification"
    assert core.detect_task(pd.Series(np.linspace(0, 1, 100))) == "regression"


def test_suggest_drop_columns_flags_ids():
    X = _mixed_df().drop(columns="label")
    X["code"] = [f"C{i}" for i in range(len(X))]  # text IDs
    drops = core.suggest_drop_columns(X)
    assert "id" in drops and "code" in drops and "city" not in drops


def test_classification_with_missing_values():
    df = _mixed_df()
    out = core.train_and_evaluate(df, "label", "classification", ["id"], list(core.get_models("classification")), cv_folds=3)
    assert not out["errors"]
    assert len(out["results"]) == 5
    assert out["results"]["Accuracy"].between(0, 1).all()
    fi = core.feature_importance(out["models"][out["best"]], out["X_test"], out["y_test"], "classification")
    assert set(fi["Feature"]) == {"age", "city", "income"}


def test_regression():
    df = datasets.load_diabetes(as_frame=True).frame
    out = core.train_and_evaluate(df, "target", "regression", [], ["Ridge Regression", "Random Forest"], cv_folds=3)
    assert out["results"]["R²"].max() > 0.3


def test_predict_single_row_and_export():
    df = _mixed_df()
    out = core.train_and_evaluate(df, "label", "classification", ["id"], ["Random Forest"], cv_folds=3)
    row = pd.DataFrame([{"age": 50.0, "city": "Z", "income": 60.0}])  # unseen category
    assert out["models"]["Random Forest"].predict(row)[0] in {"yes", "no"}
    assert len(core.model_bytes(out["models"]["Random Forest"])) > 0
