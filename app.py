import matplotlib
matplotlib.use('Agg')

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AutoML Explorer", layout="wide", page_icon="🚀")

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    h1, h2, h3 { font-family: 'Space Mono', monospace; }

    .stApp { background: #0d0f14; color: #e8eaf0; }

    .metric-card {
        background: linear-gradient(135deg, #1a1d26 0%, #1f2233 100%);
        border: 1px solid #2d3147;
        border-radius: 12px;
        padding: 1.2rem 1.5rem;
        margin: 0.4rem 0;
    }
    .metric-card h4 { color: #8b8fa8; font-size: 0.78rem; letter-spacing: 0.1em; margin: 0; text-transform: uppercase; }
    .metric-card p  { color: #e8eaf0; font-size: 1.5rem; font-weight: 600; margin: 0.3rem 0 0; }

    .best-model-banner {
        background: linear-gradient(135deg, #1e3a2f 0%, #1a3326 100%);
        border: 1px solid #2ecc71;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        color: #2ecc71;
        font-family: 'Space Mono', monospace;
        font-size: 1.05rem;
        text-align: center;
    }

    .section-header {
        color: #7c83ff;
        font-family: 'Space Mono', monospace;
        font-size: 0.85rem;
        letter-spacing: 0.15em;
        text-transform: uppercase;
        border-bottom: 1px solid #2d3147;
        padding-bottom: 0.5rem;
        margin: 1.5rem 0 0.8rem;
    }

    div[data-testid="stDataFrame"] { border: 1px solid #2d3147; border-radius: 8px; overflow: hidden; }
    .stSelectbox label, .stNumberInput label { color: #8b8fa8 !important; font-size: 0.82rem !important; }
    .stButton > button {
        background: linear-gradient(135deg, #7c83ff, #5b63ff);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-family: 'Space Mono', monospace;
        font-size: 0.9rem; cursor: pointer; width: 100%;
    }
    .stButton > button:hover { background: linear-gradient(135deg, #9198ff, #7c83ff); }
    .stDownloadButton > button {
        background: #1a1d26; border: 1px solid #2d3147; color: #e8eaf0;
        border-radius: 8px; width: 100%;
    }
    .stSuccess { background: #1e3a2f !important; border: 1px solid #2ecc71 !important; color: #2ecc71 !important; }
    .stWarning { background: #2e2714 !important; border: 1px solid #f39c12 !important; }
</style>
""", unsafe_allow_html=True)

# ── Header ───────────────────────────────────────────────────────────────────
st.markdown("# 🚀 AutoML Explorer Pro")
st.markdown("<p style='color:#8b8fa8;margin-top:-0.5rem'>Upload any CSV → clean → train → predict</p>", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="
        background: linear-gradient(135deg, #7c83ff22, #5b63ff11);
        border: 1px solid #7c83ff55;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        text-align: center;
        margin-bottom: 0.5rem;
    ">
        <div style="font-size: 1.4rem;">⬆️</div>
        <div style="
            font-family: 'Space Mono', monospace;
            color: #7c83ff;
            font-size: 0.78rem;
            letter-spacing: 0.08em;
            margin-top: 0.3rem;
        ">UPLOAD YOUR CSV HERE</div>
        <div style="color: #555; font-size: 0.72rem; margin-top: 0.2rem;">
            to start training models
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("## ⚙️ Configuration")
    file = st.file_uploader("Upload CSV", type=["csv"])
    st.markdown("---")
    st.markdown("### Preprocessing")
    test_size   = st.slider("Test Split %", 10, 40, 20) / 100
    apply_scale = st.checkbox("Feature Scaling", value=True)
    st.markdown("---")
    st.markdown("<small style='color:#555'>AutoML Explorer v2.0</small>", unsafe_allow_html=True)

# ── Main ──────────────────────────────────────────────────────────────────────
if file is None:
    st.markdown("""
    <div style="
        position: fixed;
        top: 14px;
        left: 48px;
        display: flex;
        align-items: center;
        gap: 0.6rem;
        background: linear-gradient(135deg, #7c83ff, #5b63ff);
        color: white;
        padding: 0.45rem 1rem;
        border-radius: 8px;
        font-family: 'Space Mono', monospace;
        font-size: 0.78rem;
        letter-spacing: 0.05em;
        z-index: 999;
        box-shadow: 0 0 16px rgba(124,131,255,0.5);
        animation: pulse 2s ease-in-out infinite;
    ">
        ☰ &nbsp;Upload CSV here
    </div>
    <style>
        @keyframes pulse {
            0%, 100% { box-shadow: 0 0 8px rgba(124,131,255,0.4); }
            50%       { box-shadow: 0 0 20px rgba(124,131,255,0.8); }
        }
    </style>
    """, unsafe_allow_html=True)
    st.stop()

# ─── Load ────────────────────────────────────────────────────────────────────
df_raw = pd.read_csv(file)

# ─── 1. Dataset Overview ─────────────────────────────────────────────────────
st.markdown('<p class="section-header">📂 Dataset Overview</p>', unsafe_allow_html=True)

m1, m2, m3, m4 = st.columns(4)
for col_w, label, value in [
    (m1, "Rows",     df_raw.shape[0]),
    (m2, "Columns",  df_raw.shape[1]),
    (m3, "Missing",  df_raw.isnull().sum().sum()),
    (m4, "Num Cols", df_raw.select_dtypes(include=np.number).shape[1]),
]:
    col_w.markdown(f'<div class="metric-card"><h4>{label}</h4><p>{value}</p></div>', unsafe_allow_html=True)

tab_data, tab_types, tab_missing = st.tabs(["📄 Preview", "🔢 Data Types", "🕳️ Missing Values"])

with tab_data:
    st.dataframe(df_raw.head(10), use_container_width=True)

with tab_types:
    dtype_df = pd.DataFrame({
        "Column": df_raw.dtypes.index,
        "Type":   df_raw.dtypes.astype(str).values,
        "Unique": [df_raw[c].nunique() for c in df_raw.columns],
        "Sample": [str(df_raw[c].iloc[0]) if len(df_raw) > 0 else "" for c in df_raw.columns],
    })
    st.dataframe(dtype_df, use_container_width=True)

with tab_missing:
    miss = df_raw.isnull().sum()
    miss_pct = (miss / len(df_raw) * 100).round(2)
    miss_df = pd.DataFrame({"Missing Count": miss, "Missing %": miss_pct})
    miss_df = miss_df[miss_df["Missing Count"] > 0]
    if miss_df.empty:
        st.success("✅ No missing values found!")
    else:
        st.dataframe(miss_df, use_container_width=True)

# ─── 2. Clean ────────────────────────────────────────────────────────────────
df = df_raw.dropna().reset_index(drop=True)
st.success(f"✅ Data cleaned — {len(df_raw) - len(df)} rows dropped, {len(df)} rows remaining.")

# ─── 3. Target Selection ─────────────────────────────────────────────────────
st.markdown('<p class="section-header">🎯 Target & Features</p>', unsafe_allow_html=True)

target = st.selectbox("Select Target Column", df.columns)
y = df[target]

if y.dtype not in ["object", "category"] and y.nunique() > 20:
    st.warning("⚠️ Target looks continuous (regression). AutoML works best with classification targets (categorical or low-cardinality).")
    st.stop()

X_raw  = df.drop(columns=[target])
X_enc  = pd.get_dummies(X_raw)
feature_names = X_enc.columns.tolist()

# ✅ Split FIRST before any scaling to prevent data leakage
X_arr = X_enc.values

min_class_count = y.value_counts().min()
use_stratify = y.nunique() < 20 and min_class_count >= 2

X_train, X_test, y_train, y_test = train_test_split(
    X_arr, y, test_size=test_size, random_state=42,
    stratify=y if use_stratify else None
)

# ✅ Fit scaler ONLY on train, then transform both
if apply_scale:
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)
else:
    scaler = None

st.write(f"**Train:** {len(X_train)} rows &nbsp;|&nbsp; **Test:** {len(X_test)} rows &nbsp;|&nbsp; **Features:** {len(feature_names)}")

# ─── 4. EDA Dashboard ────────────────────────────────────────────────────────
st.markdown('<p class="section-header">📊 EDA Dashboard</p>', unsafe_allow_html=True)

eda1, eda2, eda3 = st.tabs(["🌡️ Correlation Heatmap", "📉 Distributions", "🎯 Feature vs Target"])

numeric_cols = X_raw.select_dtypes(include=np.number).columns.tolist()

with eda1:
    if len(numeric_cols) < 2:
        st.info("Need at least 2 numeric columns for a correlation heatmap.")
    else:
        cols_for_corr = numeric_cols[:15]  # cap at 15 for readability
        fig, ax = plt.subplots(figsize=(10, 7))
        fig.patch.set_facecolor('#1a1d26')
        ax.set_facecolor('#1a1d26')
        corr = X_raw[cols_for_corr].corr()
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, cmap="coolwarm", annot=len(cols_for_corr) <= 10,
                    fmt=".2f", ax=ax, linewidths=0.5,
                    annot_kws={"size": 8, "color": "white"},
                    cbar_kws={"shrink": 0.8})
        ax.tick_params(colors='#8b8fa8', labelsize=9)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

with eda2:
    if not numeric_cols:
        st.info("No numeric columns to plot.")
    else:
        col_to_plot = st.selectbox("Select column", numeric_cols, key="dist_col")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        fig.patch.set_facecolor('#1a1d26')
        for ax in axes:
            ax.set_facecolor('#1a1d26')
            ax.tick_params(colors='#8b8fa8')
            for spine in ax.spines.values():
                spine.set_edgecolor('#2d3147')

        axes[0].hist(X_raw[col_to_plot].dropna(), bins=30, color='#7c83ff', edgecolor='#1a1d26', alpha=0.85)
        axes[0].set_title(f"Distribution of {col_to_plot}", color='#e8eaf0', fontsize=10)
        axes[0].set_ylabel("Count", color='#8b8fa8')

        sns.boxplot(y=X_raw[col_to_plot].dropna(), ax=axes[1],
                    color='#5b63ff', linewidth=1.5,
                    flierprops=dict(marker='o', markerfacecolor='#7c83ff', markersize=4))
        axes[1].set_title(f"Boxplot of {col_to_plot}", color='#e8eaf0', fontsize=10)
        axes[1].set_ylabel("")

        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

with eda3:
    if not numeric_cols:
        st.info("No numeric columns for feature vs target plot.")
    else:
        feat_col = st.selectbox("Select feature", numeric_cols, key="fvt_col")
        fig, ax = plt.subplots(figsize=(9, 4))
        fig.patch.set_facecolor('#1a1d26')
        ax.set_facecolor('#1a1d26')
        ax.tick_params(colors='#8b8fa8')
        for spine in ax.spines.values():
            spine.set_edgecolor('#2d3147')

        palette = sns.color_palette("husl", y.nunique())
        for i, cls in enumerate(sorted(y.unique())):
            mask = y == cls
            ax.scatter(X_raw.loc[mask.values, feat_col], [i] * mask.sum(),
                       label=str(cls), color=palette[i], alpha=0.5, s=18)
        ax.set_xlabel(feat_col, color='#8b8fa8')
        ax.set_yticks(range(y.nunique()))
        ax.set_yticklabels([str(c) for c in sorted(y.unique())], color='#8b8fa8')
        ax.set_title(f"{feat_col}  vs  {target}", color='#e8eaf0')
        ax.legend(fontsize=8, labelcolor='#e8eaf0', facecolor='#1a1d26', edgecolor='#2d3147')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

# ─── 5. Model Training ───────────────────────────────────────────────────────
st.markdown('<p class="section-header">🤖 Model Training & Comparison</p>', unsafe_allow_html=True)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
}

results     = {}
trained     = {}
report_data = {}

prog = st.progress(0, text="Training models…")
for i, (name, model) in enumerate(models.items()):
    prog.progress((i + 1) / len(models), text=f"Training {name}…")
    try:
        model.fit(X_train, y_train)
        preds          = model.predict(X_test)
        acc            = accuracy_score(y_test, preds)
        results[name]  = round(acc * 100, 2)
        trained[name]  = model
        report_data[name] = classification_report(y_test, preds, output_dict=True, zero_division=0)
    except Exception as e:
        st.warning(f"{name} failed: {e}")

prog.empty()

if not results:
    st.error("All models failed. Check your target column.")
    st.stop()

# Results table
results_df = pd.DataFrame(results.items(), columns=["Model", "Accuracy (%)"])
results_df = results_df.sort_values("Accuracy (%)", ascending=False).reset_index(drop=True)
st.dataframe(results_df, use_container_width=True)

# Accuracy bar chart
fig, ax = plt.subplots(figsize=(8, 3.5))
fig.patch.set_facecolor('#1a1d26')
ax.set_facecolor('#1a1d26')
colors = ['#2ecc71' if v == max(results.values()) else '#7c83ff' for v in results.values()]
bars = ax.barh(list(results.keys()), list(results.values()), color=colors, height=0.5)
ax.set_xlim(0, 100)
ax.set_xlabel("Accuracy (%)", color='#8b8fa8')
ax.tick_params(colors='#8b8fa8')
for spine in ax.spines.values():
    spine.set_edgecolor('#2d3147')
for bar, val in zip(bars, results.values()):
    ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%", va='center', color='#e8eaf0', fontsize=9)
plt.tight_layout()
st.pyplot(fig)
plt.close()

# Best model
best_model_name = max(results, key=results.get)
best_model      = trained[best_model_name]
st.markdown(f'<div class="best-model-banner">🏆 Best Model: {best_model_name} &nbsp;|&nbsp; Accuracy: {results[best_model_name]}%</div>', unsafe_allow_html=True)

# ─── 6. Model Insights ───────────────────────────────────────────────────────
st.markdown('<p class="section-header">📈 Model Insights</p>', unsafe_allow_html=True)

ins1, ins2 = st.tabs(["🔥 Feature Importance", "📋 Classification Report"])

with ins1:
    fi_model_name = st.selectbox("Model", [k for k in trained if hasattr(trained[k], "feature_importances_")], key="fi_sel")

    if fi_model_name:
        importances   = trained[fi_model_name].feature_importances_
        fi_df         = pd.DataFrame({"Feature": feature_names, "Importance": importances})
        fi_df         = fi_df.sort_values("Importance", ascending=False).head(20)

        fig, ax = plt.subplots(figsize=(9, max(4, len(fi_df) * 0.35)))
        fig.patch.set_facecolor('#1a1d26')
        ax.set_facecolor('#1a1d26')
        cmap   = plt.cm.get_cmap('RdYlGn')
        colors = [cmap(v / fi_df["Importance"].max()) for v in fi_df["Importance"]]
        ax.barh(fi_df["Feature"], fi_df["Importance"], color=colors, height=0.6)
        ax.set_xlabel("Importance", color='#8b8fa8')
        ax.tick_params(colors='#8b8fa8', labelsize=8)
        ax.invert_yaxis()
        for spine in ax.spines.values():
            spine.set_edgecolor('#2d3147')
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    else:
        st.info("Feature importance is only available for tree-based models (Decision Tree, Random Forest).")

with ins2:
    rpt_model = st.selectbox("Model", list(report_data.keys()), key="rpt_sel")
    if rpt_model:
        rpt = report_data[rpt_model]
        rpt_rows = []
        for cls, metrics in rpt.items():
            if isinstance(metrics, dict):
                rpt_rows.append({
                    "Class":     cls,
                    "Precision": round(metrics.get("precision", 0), 3),
                    "Recall":    round(metrics.get("recall", 0), 3),
                    "F1-Score":  round(metrics.get("f1-score", 0), 3),
                    "Support":   int(metrics.get("support", 0)),
                })
        st.dataframe(pd.DataFrame(rpt_rows), use_container_width=True)

# ─── 7. Prediction Panel ─────────────────────────────────────────────────────
st.markdown('<p class="section-header">🎯 Prediction Panel</p>', unsafe_allow_html=True)

st.write(f"Using **{best_model_name}** — enter values for each feature below:")

input_vals = {}
num_features = len(feature_names)
cols_per_row = 4
rows = (num_features + cols_per_row - 1) // cols_per_row

for r in range(rows):
    cols = st.columns(cols_per_row)
    for c in range(cols_per_row):
        idx = r * cols_per_row + c
        if idx < num_features:
            fname = feature_names[idx]
            # Use median of that feature as default
            if fname in X_enc.columns:
                default_val = float(X_enc[fname].median())
            else:
                default_val = 0.0
            input_vals[fname] = cols[c].number_input(fname, value=default_val, key=f"inp_{idx}")

if st.button("🔮 Predict"):
    input_arr = np.array([input_vals[f] for f in feature_names]).reshape(1, -1)
    if apply_scale and scaler is not None:
        input_arr = scaler.transform(input_arr)
    pred       = best_model.predict(input_arr)[0]
    proba_text = ""
    if hasattr(best_model, "predict_proba"):
        proba = best_model.predict_proba(input_arr)[0]
        classes = best_model.classes_
        proba_text = "  |  " + "  ".join([f"{c}: {p*100:.1f}%" for c, p in zip(classes, proba)])
    st.success(f"**Prediction: {pred}**{proba_text}")

# ─── 8. Download ─────────────────────────────────────────────────────────────
st.markdown('<p class="section-header">📥 Download</p>', unsafe_allow_html=True)

dcol1, dcol2 = st.columns(2)
with dcol1:
    csv = df.to_csv(index=False)
    st.download_button("⬇️ Download Cleaned Data", csv, "cleaned_data.csv", "text/csv")

with dcol2:
    results_csv = results_df.to_csv(index=False)
    st.download_button("⬇️ Download Model Results", results_csv, "model_results.csv", "text/csv")
