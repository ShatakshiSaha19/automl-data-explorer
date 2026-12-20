import numpy as np
import pandas as pd
import pytest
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


def _trained(models=("Logistic Regression",)):
    return core.train_and_evaluate(_mixed_df(), "label", "classification", ["id"], list(models), cv_folds=3)


def test_baseline_matches_majority_class():
    out = _trained()
    majority = out["y_test"].value_counts(normalize=True).max()
    assert abs(out["baseline"]["Accuracy"] - majority) < 0.03
    assert out["results"].iloc[0]["F1 (weighted)"] > out["baseline"]["F1 (weighted)"]


def test_overfitting_flag():
    assert core.is_overfitting({"Train score": 1.0, "cv": 0.7}, "cv")
    assert not core.is_overfitting({"Train score": 0.82, "cv": 0.8}, "cv")


def test_predict_batch():
    out = _trained()
    pipe, X_train = out["models"]["Logistic Regression"], out["X_train"]
    new = pd.DataFrame({"city": ["A", None, "Z"], "income": ["50", "oops", 40], "age": [60, None, 20], "note": list("xyz")})
    result = core.predict_batch(pipe, new, X_train, "label", "classification")
    assert len(result) == 3 and "note" in result
    assert result["Predicted label"].isin(["yes", "no"]).all()
    with pytest.raises(ValueError, match="income"):
        core.predict_batch(pipe, new.drop(columns="income"), X_train, "label", "classification")


def test_boolean_feature_is_used_at_prediction_time():
    flag = np.tile([True, False], 100)
    df = pd.DataFrame({"flag": flag, "x": np.random.default_rng(0).normal(size=200), "y": np.where(flag, "a", "b")})
    out = core.train_and_evaluate(df, "y", "classification", [], ["Logistic Regression"], cv_folds=3)
    new = pd.DataFrame({"flag": [True, False], "x": [0.0, 0.0]})
    result = core.predict_batch(out["models"]["Logistic Regression"], new, out["X_train"], "y", "classification")
    assert result["Predicted y"].tolist() == ["a", "b"]


def test_summary_mentions_best_model_and_baseline():
    out = _trained()
    text = core.summarize(out, "label", "classification", ["age"])
    assert out["best"] in text and "baseline" in text and "age" in text


def test_read_csv_handles_common_formats():
    df = pd.DataFrame({"city": ["São Paulo", "Zürich"], "x": [1.5, 2.5]})
    for raw in (df.to_csv(index=False).encode("utf-8"), df.to_csv(index=False).encode("cp1252"),
                df.to_csv(index=False, sep=";").encode("utf-8-sig"), df.to_csv(index=False, sep="\t").encode()):
        out = core.read_csv(raw)
        assert out.columns.tolist() == ["city", "x"] and out["city"].tolist() == df["city"].tolist()
    assert core.read_csv(b"a,b\n1,inf\n2,3\n")["b"].isna().sum() == 1


def test_default_target_skips_dates_and_empty_columns():
    df = _mixed_df().assign(date=pd.date_range("2024", periods=200).astype(str), empty=np.nan)
    assert core.default_target(df) == "label"


def test_check_target():
    labels = pd.Series(["yes", "no"] * 20, name="t")
    assert core.check_target(labels, "classification") is None
    assert "same value" in core.check_target(pd.Series(["a"] * 20, name="t"), "classification")
    assert "numeric" in core.check_target(labels, "regression")
    assert "ID" in core.check_target(pd.Series([f"u{i}" for i in range(20)], name="t"), "classification")
    assert "only 5" in core.check_target(labels.head(5), "classification")
