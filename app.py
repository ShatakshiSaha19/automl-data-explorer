import html
import importlib
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn import datasets

import automl_core as core

st.set_page_config(page_title="AutoML Data Explorer", page_icon="🚀", layout="wide")

# Streamlit Cloud can update app.py while keeping an old automl_core in memory.
# Reload it (and drop old cached results) whenever the file has changed.
_core_mtime = os.path.getmtime(core.__file__)
if getattr(core, "_loaded_mtime", None) != _core_mtime:
    core = importlib.reload(core)
    core._loaded_mtime = _core_mtime
    st.cache_data.clear()
    st.cache_resource.clear()

ACCENT = "#7c83ff"
GOOD = "#2ecc71"

# ── Styles (responsive) ──────────────────────────────────────────────────────
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.block-container { padding-top: 4.5rem; padding-bottom: 3rem; max-width: 1200px; }

.hero { padding: 1.6rem 1.8rem; border-radius: 16px;
        background: radial-gradient(circle at top left, #2a2f5a 0%, #151827 60%);
        border: 1px solid #2d3147; margin-bottom: 1.2rem; }
.hero h1 { font-size: 2.1rem; margin: 0 0 .3rem; color: #fff; }
.hero p  { color: #a4a9c4; margin: 0; font-size: 1rem; }
.pill { display:inline-block; padding: .2rem .65rem; margin: .7rem .35rem 0 0; border-radius: 999px;
        background: #7c83ff22; border: 1px solid #7c83ff55; color: #c3c6ff; font-size: .78rem; }

.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .8rem; margin: .4rem 0 1rem; }
.kpi { background: #171a26; border: 1px solid #2d3147; border-radius: 12px; padding: .9rem 1.1rem; }
.kpi span { color: #8b8fa8; font-size: .72rem; text-transform: uppercase; letter-spacing: .08em; }
.kpi b { display:block; color: #fff; font-size: 1.45rem; margin-top: .2rem; }

.feature-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: .8rem; margin: 1rem 0; }
.feature { background: #171a26; border: 1px solid #2d3147; border-radius: 12px; padding: 1rem 1.1rem; }
.feature h4 { margin: 0 0 .3rem; color: #fff; font-size: 1rem; }
.feature p  { margin: 0; color: #8b8fa8; font-size: .88rem; }

.best { background: linear-gradient(135deg, #16352a, #122a21); border: 1px solid #2ecc71;
        border-radius: 12px; padding: .9rem 1.2rem; color: #2ecc71; font-weight: 600; margin: .6rem 0 1rem; }

.summary { background: #171a26; border: 1px solid #2d3147; border-left: 4px solid #7c83ff; border-radius: 10px;
           padding: .9rem 1.1rem; color: #e8eaf0; line-height: 1.6; margin-bottom: .6rem; }

.stTabs [data-baseweb="tab-list"] { gap: .3rem; overflow-x: auto; flex-wrap: nowrap; }
.stTabs [data-baseweb="tab"] { white-space: nowrap; }
div[data-testid="stDataFrame"] { border-radius: 10px; }
/* hide Streamlit Cloud 'Fork' / GitHub toolbar buttons */
[data-testid="stToolbarActions"], .stAppDeployButton, [data-testid="stAppDeployButton"] { display: none !important; }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button { border-radius: 10px; font-weight: 600; width: 100%; }

@media (max-width: 640px) {
  .block-container { padding: 4.2rem .8rem 2rem; }
  .hero { padding: 1.1rem 1.1rem; }
  .hero h1 { font-size: 1.45rem; }
  .hero p { font-size: .9rem; }
  .kpi b { font-size: 1.15rem; }
  .kpi-grid { grid-template-columns: repeat(2, 1fr); }
}
</style>
""",
    unsafe_allow_html=True,
)


def kpis(items):
    cells = "".join(f'<div class="kpi"><span>{k}</span><b>{v}</b></div>' for k, v in items)
    st.markdown(f'<div class="kpi-grid">{cells}</div>', unsafe_allow_html=True)


def style_fig(fig, height=380):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return fig


def show(fig, height=380):
    st.plotly_chart(style_fig(fig, height), width="stretch", config={"displaylogo": False})


# ── Sample datasets (so the live demo works without a file) ─────────────────
def _titanic_like():
    rng = np.random.default_rng(7)
    n = 800
    pclass = rng.choice([1, 2, 3], n, p=[0.25, 0.25, 0.5])
    sex = rng.choice(["male", "female"], n, p=[0.6, 0.4])
    age = np.clip(rng.normal(30, 14, n), 1, 80).round()
    fare = np.round(np.where(pclass == 1, 80, np.where(pclass == 2, 25, 10)) * rng.lognormal(0, 0.4, n), 2)
    embarked = rng.choice(["S", "C", "Q"], n, p=[0.7, 0.2, 0.1])
    logit = 1.2 * (sex == "female") * 2 - 0.9 * (pclass - 2) - 0.02 * (age - 30) - 0.6
    survived = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    df = pd.DataFrame(
        {"PassengerId": np.arange(1, n + 1), "Pclass": pclass, "Sex": sex, "Age": age,
         "Fare": fare, "Embarked": embarked, "Survived": survived}
    )
    df.loc[rng.random(n) < 0.15, "Age"] = np.nan  # realistic missing values
    df.loc[rng.random(n) < 0.02, "Embarked"] = np.nan
    return df


def _sk(loader, target_name, label_map=None):
    d = loader(as_frame=True)
    df = d.frame.copy()
    if "target" in df.columns:
        df = df.rename(columns={"target": target_name})
    if label_map is not None:
        df[target_name] = df[target_name].map(dict(enumerate(label_map)))
    return df


SAMPLES = {
    "🚢 Passenger survival (synthetic, mixed types + missing values)": (lambda: _titanic_like(), "Survived"),
    "🌸 Iris species (multi-class)": (lambda: _sk(datasets.load_iris, "species", ["setosa", "versicolor", "virginica"]), "species"),
    "🩺 Breast cancer (binary)": (lambda: _sk(datasets.load_breast_cancer, "diagnosis", ["malignant", "benign"]), "diagnosis"),
    "📈 Diabetes progression (regression)": (lambda: _sk(datasets.load_diabetes, "progression"), "progression"),
}


@st.cache_data(show_spinner=False)
def load_sample(name):
    return SAMPLES[name][0]()


@st.cache_data(show_spinner=False)
def load_csv(raw: bytes):
    return core.read_csv(raw)


@st.cache_resource(show_spinner=False)
def run_training(df, target, task, drop_cols, model_names, test_size, cv_folds, scale):
    return core.train_and_evaluate(df, target, task, list(drop_cols), list(model_names), test_size, cv_folds, scale)


@st.cache_data(show_spinner=False)
def cached_importance(_pipe, key, X_test, y_test, task):
    return core.feature_importance(_pipe, X_test, y_test, task)


# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero">
  <h1>🚀 AutoML Data Explorer</h1>
  <p>Upload a CSV, explore it, and train and compare machine learning models. Then download the best one. No code needed.</p>
  <span class="pill">Classification</span><span class="pill">Regression</span>
  <span class="pill">Cross-validation</span><span class="pill">Explainability</span><span class="pill">Live predictions</span>
</div>
""",
    unsafe_allow_html=True,
)

# ── Data source (in main area so it is visible on mobile too) ──────────────
src_col1, src_col2 = st.columns([1, 1])
with src_col1:
    upload = st.file_uploader("Upload your CSV", type=["csv"], help="Max 200 MB. The first row must be a header.")
with src_col2:
    sample_name = st.selectbox("…or try a sample dataset", ["—"] + list(SAMPLES), index=0)

df_raw, default_target, source = None, None, None
if upload is not None:
    try:
        df_raw = load_csv(upload.getvalue())
        source = upload.name
    except Exception as e:
        st.error(f"Could not read this CSV: {e}")
        st.stop()
elif sample_name != "—":
    df_raw = load_sample(sample_name)
    default_target = SAMPLES[sample_name][1]
    source = sample_name

if df_raw is None:
    st.markdown(
        """
<div class="feature-grid">
  <div class="feature"><h4>🧹 Smart preprocessing</h4><p>Fills in missing values, one-hot encodes categories, scales features and drops ID columns. It runs inside a scikit-learn Pipeline, so no test data leaks into training.</p></div>
  <div class="feature"><h4>📊 Interactive EDA</h4><p>A column profile, missing-value map, correlation heatmap, distributions and feature-vs-target charts.</p></div>
  <div class="feature"><h4>🤖 Model comparison</h4><p>Trains 5 algorithms and ranks them with k-fold cross-validation, using F1 or ROC-AUC for classification and R², MAE or RMSE for regression.</p></div>
  <div class="feature"><h4>🔍 Explainability</h4><p>Permutation feature importance, a confusion matrix, and predicted-vs-actual and residual plots.</p></div>
  <div class="feature"><h4>🎯 Predict & export</h4><p>A form for making predictions on new rows, with class probabilities. You can download the trained pipeline as a .joblib file.</p></div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.info("👆 Upload a CSV or pick a sample dataset to begin.")
    st.stop()

if df_raw.empty or df_raw.shape[1] < 2:
    st.error("The dataset needs at least 2 columns and 1 row.")
    st.stop()

# ── Sidebar: configuration ──────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Setup")
    cols = df_raw.columns.tolist()
    t_idx = cols.index(default_target if default_target in cols else core.default_target(df_raw))
    target = st.selectbox("🎯 Target column", cols, index=t_idx)
    detected = core.detect_task(df_raw[target].dropna())
    task = st.radio("Problem type", ["classification", "regression"],
                    index=0 if detected == "classification" else 1, horizontal=True,
                    help=f"Auto-detected: {detected}")

    features_all = [c for c in cols if c != target]
    suggested = core.suggest_drop_columns(df_raw[features_all])
    drop_cols = st.multiselect("Exclude columns", features_all, default=suggested,
                               help="ID-like and constant columns are excluded automatically.")
    if len(drop_cols) == len(features_all):
        st.error("Keep at least one feature.")
        st.stop()

    st.markdown("### Training")
    all_models = list(core.get_models(task))
    model_names = st.multiselect("Models", all_models, default=all_models)
    test_size = st.slider("Test split %", 10, 40, 20, step=5) / 100
    cv_folds = st.slider("Cross-validation folds", 3, 10, 5)
    scale = st.toggle("Standardize numeric features", value=True)
    st.caption(f"Data: **{source}**")

# ── Tabs ─────────────────────────────────────────────────────────────────────
problem = core.check_target(df_raw[target], task)
if problem:
    st.error(f"{problem} Choose another target column or problem type in the sidebar (» at the top left on phones).")
    st.stop()

st.caption(f"Predicting `{target}` ({task}). To change the target or settings, open the sidebar (» at the top left on phones).")
t_data, t_eda, t_train, t_insight, t_pred = st.tabs(
    ["📂 Data", "📊 Explore", "🤖 Train & Compare", "🔍 Insights", "🎯 Predict"]
)

n_missing = int(df_raw.isna().sum().sum())
with t_data:
    kpis([
        ("Rows", f"{len(df_raw):,}"),
        ("Columns", df_raw.shape[1]),
        ("Missing cells", f"{n_missing:,}"),
        ("Numeric cols", df_raw.select_dtypes(include=np.number).shape[1]),
        ("Duplicates", int(df_raw.duplicated().sum())),
    ])
    st.dataframe(df_raw.head(50), width="stretch", height=320)
    st.markdown("#### Column profile")
    profile = pd.DataFrame({
        "Type": df_raw.dtypes.astype(str),
        "Missing %": (df_raw.isna().mean() * 100).round(1),
        "Unique": df_raw.nunique(),
        "Example": [str(df_raw[c].dropna().iloc[0]) if df_raw[c].notna().any() else "" for c in df_raw.columns],
        "Role": ["🎯 target" if c == target else ("⛔ excluded" if c in drop_cols else "feature") for c in df_raw.columns],
    })
    st.dataframe(profile, width="stretch")
    if n_missing:
        miss = (df_raw.isna().mean() * 100).sort_values(ascending=False)
        miss = miss[miss > 0].reset_index()
        miss.columns = ["Column", "Missing %"]
        show(px.bar(miss, x="Column", y="Missing %", title="Missing values (filled in automatically during training)",
                    color_discrete_sequence=[ACCENT]), 300)

feat_df = df_raw.drop(columns=[target] + drop_cols)
num_cols = feat_df.select_dtypes(include=np.number).columns.tolist()
cat_cols = [c for c in feat_df.columns if c not in num_cols]

with t_eda:
    e1, e2, e3, e4 = st.tabs(["Target", "Distributions", "Correlations", "Feature vs target"])
    with e1:
        if task == "classification":
            vc = df_raw[target].astype(str).value_counts().reset_index()
            vc.columns = [target, "Count"]
            show(px.bar(vc, x=target, y="Count", title=f"Class balance: {target}", color=target), 340)
            ratio = vc["Count"].min() / vc["Count"].max()
            if ratio < 0.3:
                st.warning(f"⚠️ The classes are imbalanced (smallest/largest = {ratio:.2f}), so rank models by F1 rather than accuracy.")
        else:
            show(px.histogram(df_raw, x=target, nbins=40, marginal="box", title=f"Distribution of {target}",
                              color_discrete_sequence=[ACCENT]), 380)
    with e2:
        all_feats = num_cols + cat_cols
        if all_feats:
            col = st.selectbox("Column", all_feats, key="dist")
            if col in num_cols:
                show(px.histogram(df_raw, x=col, nbins=40, marginal="box", color_discrete_sequence=[ACCENT],
                                  title=f"Distribution of {col}"))
            else:
                vc = df_raw[col].astype(str).value_counts().head(25).reset_index()
                vc.columns = [col, "Count"]
                show(px.bar(vc, x=col, y="Count", title=f"Top categories: {col}", color_discrete_sequence=[ACCENT]))
    with e3:
        corr_cols = num_cols + ([target] if pd.api.types.is_numeric_dtype(df_raw[target]) else [])
        if len(corr_cols) < 2:
            st.info("You need at least 2 numeric columns for a correlation matrix.")
        else:
            corr_cols = corr_cols[:20]
            corr = df_raw[corr_cols].corr().round(2)
            fig = px.imshow(corr, text_auto=len(corr_cols) <= 12, color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            aspect="auto", title="Pearson correlation")
            show(fig, 520)
    with e4:
        all_feats = num_cols + cat_cols
        if all_feats:
            col = st.selectbox("Feature", all_feats, key="fvt")
            plot_df = df_raw[[col, target]].dropna()
            if task == "classification":
                plot_df[target] = plot_df[target].astype(str)
                if col in num_cols:
                    fig = px.box(plot_df, x=target, y=col, color=target, points="outliers", title=f"{col} by {target}")
                else:
                    fig = px.histogram(plot_df, x=col, color=target, barmode="group", title=f"{col} by {target}")
            else:
                if col in num_cols:
                    fig = px.scatter(plot_df, x=col, y=target, opacity=0.6, title=f"{target} vs {col}",
                                     color_discrete_sequence=[ACCENT])
                else:
                    fig = px.box(plot_df, x=col, y=target, title=f"{target} by {col}")
            show(fig)

# ── Training ─────────────────────────────────────────────────────────────────
with t_train:
    if not model_names:
        st.warning("Select at least one model in the sidebar.")
        st.stop()
    if task == "classification" and df_raw[target].nunique() > 50:
        st.warning("This target has more than 50 classes. Did you mean regression?")

    with st.spinner(f"Training {len(model_names)} models with {cv_folds}-fold cross-validation…"):
        try:
            out = run_training(df_raw, target, task, tuple(drop_cols), tuple(model_names), test_size, cv_folds, scale)
        except Exception as e:
            st.error(f"Training failed: {e}")
            st.stop()

    for name, err in out["errors"].items():
        st.warning(f"{name} failed: {err}")
    res = out["results"]
    if res.empty:
        st.error("All models failed. Check the target column and settings.")
        st.stop()

    best = out["best"]
    rank_col = out["rank_col"]
    best_row = res.iloc[0]
    if task == "classification":
        st.markdown(f'<div class="best">🏆 Best model: {best} · CV F1 {best_row[rank_col]:.3f} '
                    f'· Test accuracy {best_row["Accuracy"]:.1%}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="best">🏆 Best model: {best} · CV R² {best_row[rank_col]:.3f} '
                    f'· Test RMSE {best_row["RMSE"]:.3f}</div>', unsafe_allow_html=True)

    with st.spinner("Writing the summary…"):
        best_fi = cached_importance(out["models"][best], (source, target, task, tuple(drop_cols), best, test_size, scale),
                                    out["X_test"], out["y_test"], task)
    top_features = best_fi.loc[best_fi["Importance"] > 0, "Feature"].head(3).tolist()
    st.markdown("#### 📝 Summary")
    summary = html.escape(core.summarize(out, target, task, top_features))
    st.html(f'<div class="summary">{summary}</div>')

    base = out["baseline"]
    if task == "classification":
        versus = [("Baseline accuracy", f"{base['Accuracy']:.1%}"), ("Best model accuracy", f"{best_row['Accuracy']:.1%}"),
                  ("Baseline F1", f"{base['F1 (weighted)']:.3f}"), ("Best model F1", f"{best_row['F1 (weighted)']:.3f}")]
    else:
        versus = [("Baseline RMSE", f"{base['RMSE']:,.2f}"), ("Best model RMSE", f"{best_row['RMSE']:,.2f}"),
                  ("Baseline R²", f"{base['R²']:.3f}"), ("Best model R²", f"{best_row['R²']:.3f}")]
    kpis(versus)
    st.caption("The baseline ignores every feature and always guesses "
               + ("the most common class." if task == "classification" else "the average value.")
               + " A useful model has to beat it.")

    kpis([
        ("Train rows", f"{len(out['X_train']):,}"),
        ("Test rows", f"{len(out['X_test']):,}"),
        ("Features used", len(out["features"])),
        ("Models trained", len(res)),
    ])

    fmt = {c: "{:.3f}" for c in res.columns if c not in ("Model",)}
    fmt["Train time (s)"] = "{:.2f}"
    st.dataframe(res.style.format(fmt, na_rep="—").highlight_max(
        subset=[c for c in res.columns if c not in ("Model", "MAE", "RMSE", "CV std", "Train score", "Train time (s)")],
        color="#16352a"), width="stretch", hide_index=True)

    metric_opts = [c for c in res.columns if c not in ("Model", "Train time (s)")]
    metric = st.selectbox("Compare models by", metric_opts, index=metric_opts.index(rank_col))
    chart = res.sort_values(metric, ascending=metric in ("MAE", "RMSE", "CV std"))
    fig = px.bar(chart, x=metric, y="Model", orientation="h", text=chart[metric].round(3),
                 color=chart["Model"].eq(best).map({True: "Best", False: "Other"}),
                 color_discrete_map={"Best": GOOD, "Other": ACCENT})
    fig.update_layout(showlegend=False, yaxis_title=None)
    fig.update_traces(textposition="inside", insidetextanchor="start")
    if "CV" in metric and "std" not in metric:
        fig.update_traces(error_x=dict(array=chart["CV std"], color="#a4a9c4"))
    if metric in base:
        fig.add_vline(x=base[metric], line_dash="dash", line_color="#f39c12", annotation_text="baseline")
    show(fig, 120 + 45 * len(chart))
    st.caption("Models are ranked by mean cross-validation score on the training set, which is more reliable than "
               "a single test split. Test metrics come from a held-out set the models never saw.")

    st.markdown("#### 🧠 Overfitting check")
    gap = res[["Model", "Train score", rank_col]].copy()
    gap["Gap"] = gap["Train score"] - gap[rank_col]
    gap["Status"] = ["⚠️ Possible overfitting" if core.is_overfitting(r, rank_col) else "✅ Looks fine" for _, r in res.iterrows()]
    st.dataframe(gap.style.format({c: "{:.3f}" for c in ("Train score", rank_col, "Gap")}), width="stretch", hide_index=True)
    st.caption(f"A model is flagged when its training score is more than {core.OVERFIT_GAP:.2f} above its cross-validation score. "
               "Random forests often score near 1.0 on their own training data, so judge them mainly by the CV score.")

    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download results (CSV)", res.to_csv(index=False), "model_results.csv", "text/csv")
    d2.download_button(f"⬇️ Download best model ({best}, .joblib)", core.model_bytes(out["models"][best]),
                       "best_model.joblib", "application/octet-stream")

# ── Insights ─────────────────────────────────────────────────────────────────
with t_insight:
    sel = st.selectbox("Model", list(res["Model"]), key="ins_model")
    pipe = out["models"][sel]
    X_test, y_test = out["X_test"], out["y_test"]

    c1, c2 = st.columns(2)
    with c1:
        with st.spinner("Computing permutation importance…"):
            fi = cached_importance(pipe, (source, target, task, tuple(drop_cols), sel, test_size, scale), X_test, y_test, task)
        top = fi.head(15).iloc[::-1]
        fig = px.bar(top, x="Importance", y="Feature", orientation="h", error_x="Std",
                     title="Permutation feature importance", color_discrete_sequence=[ACCENT])
        fig.update_layout(yaxis_title=None)
        show(fig, 140 + 28 * len(top))
        st.caption("This shows how much the score drops when a feature's values are shuffled. A bigger drop means the feature matters more.")

    with c2:
        if task == "classification":
            cm, labels = core.confusion(pipe, X_test, y_test)
            fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale="Blues",
                            labels=dict(x="Predicted", y="Actual", color="Count"), title="Confusion matrix")
            show(fig, 420)
        else:
            pred = pipe.predict(X_test)
            pv = pd.DataFrame({"Actual": y_test.values, "Predicted": pred})
            fig = px.scatter(pv, x="Actual", y="Predicted", opacity=0.6, title="Predicted vs actual",
                             color_discrete_sequence=[ACCENT])
            lo, hi = float(pv.min().min()), float(pv.max().max())
            fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", line=dict(dash="dash", color=GOOD),
                                     name="Perfect"))
            show(fig, 420)

    if task == "regression":
        pred = pipe.predict(X_test)
        resid = pd.DataFrame({"Predicted": pred, "Residual": y_test.values - pred})
        fig = px.scatter(resid, x="Predicted", y="Residual", opacity=0.6, title="Residuals (should look like random noise around 0)",
                         color_discrete_sequence=[ACCENT])
        fig.add_hline(y=0, line_dash="dash", line_color=GOOD)
        show(fig, 340)

# ── Predict ──────────────────────────────────────────────────────────────────
with t_pred:
    st.markdown(f"Predicting with **{best}** (the best model). Values start at the median or most common value from the training data.")
    pipe = out["models"][best]
    Xtr = out["X_train"]
    with st.form("predict"):
        inputs = {}
        grid = st.columns(3)
        for i, f in enumerate(out["features"]):
            with grid[i % 3]:
                s = Xtr[f]
                vals = s.dropna()
                is_whole = pd.api.types.is_numeric_dtype(s) and len(vals) > 0 and bool(np.all(vals % 1 == 0))
                if is_whole and vals.nunique() <= 10:
                    # Small set of codes (e.g. class 1/2/3, 0/1 flags): a dropdown, not a free number
                    opts = sorted(int(v) for v in vals.unique())
                    mode = int(vals.mode().iloc[0])
                    inputs[f] = st.selectbox(f, opts, index=opts.index(mode))
                elif is_whole:
                    inputs[f] = st.number_input(f, value=int(vals.median()), step=1,
                                                min_value=int(vals.min()), max_value=int(vals.max()),
                                                help=f"Range in data: {int(vals.min())} to {int(vals.max())}")
                elif pd.api.types.is_numeric_dtype(s):
                    med = float(vals.median()) if len(vals) else 0.0
                    inputs[f] = st.number_input(f, value=round(med, 2), format="%.2f",
                                                help=f"Range in data: {vals.min():.2f} to {vals.max():.2f}")
                else:
                    opts = s.dropna().astype(str).value_counts().index.tolist()[:200]
                    inputs[f] = st.selectbox(f, opts if opts else [""])
        submitted = st.form_submit_button("🔮 Predict", type="primary")
    if submitted:
        row = pd.DataFrame([inputs])
        pred = pipe.predict(row)[0]
        if task == "classification":
            conf = ""
            if hasattr(pipe, "predict_proba"):
                proba = pd.DataFrame({"Class": [str(c) for c in pipe.classes_], "Probability": pipe.predict_proba(row)[0]})
                conf = f" · {proba['Probability'].max():.0%} confident"
            st.success(f"### {target} = **{pred}**{conf}")
            if conf:
                proba = proba.sort_values("Probability")
                fig = px.bar(proba, x="Probability", y="Class", orientation="h",
                             text=proba["Probability"].map("{:.1%}".format), title=f"Probability of each {target} class",
                             color=proba["Class"].eq(str(pred)).map({True: "Predicted", False: "Other"}),
                             color_discrete_map={"Predicted": GOOD, "Other": ACCENT})
                fig.update_xaxes(range=[0, 1], tickformat=".0%")
                fig.update_layout(showlegend=False, yaxis_title=target, yaxis_type="category")
                show(fig, 140 + 40 * len(proba))
        else:
            st.success(f"### Predicted {target}: **{pred:,.3f}**")

    st.markdown("---")
    st.markdown("#### 📄 Predict a whole CSV")
    st.markdown("Upload new rows with the same feature columns. The target column isn't needed.")
    st.download_button("⬇️ Download an example file", out["X_test"].head(10).to_csv(index=False),
                       "example_to_predict.csv", "text/csv")
    batch_file = st.file_uploader("CSV to predict", type=["csv"], key="batch")
    if batch_file is not None:
        try:
            batch = core.predict_batch(pipe, load_csv(batch_file.getvalue()), Xtr, target, task)
        except Exception as e:
            st.error(f"Could not predict this file: {e}")
        else:
            st.success(f"Predicted {len(batch):,} rows with {best}.")
            st.dataframe(batch.head(50), width="stretch")
            st.download_button("⬇️ Download predictions (CSV)", batch.to_csv(index=False), "predictions.csv", "text/csv")
