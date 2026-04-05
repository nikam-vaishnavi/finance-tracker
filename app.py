import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings("ignore")

# ─── Page Config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Revenue Oracle | ML Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg: #0a0c10;
    --surface: #111318;
    --surface2: #181b22;
    --border: #1f2330;
    --accent: #f0c040;
    --accent2: #4af0a0;
    --accent3: #f06060;
    --text: #e8eaf0;
    --muted: #6b7280;
    --card-shadow: 0 4px 24px rgba(0,0,0,0.5);
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}

.stApp { background: var(--bg); }

/* Sidebar */
[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--border);
}
[data-testid="stSidebar"] * { color: var(--text) !important; }

/* Hero */
.hero {
    background: linear-gradient(135deg, #111318 0%, #0d1520 50%, #0a1010 100%);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 2.5rem 3rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -60px; right: -60px;
    width: 200px; height: 200px;
    background: radial-gradient(circle, rgba(240,192,64,0.12) 0%, transparent 70%);
    border-radius: 50%;
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.8rem;
    color: var(--accent);
    line-height: 1.1;
    margin: 0 0 0.4rem 0;
}
.hero-sub {
    font-size: 1rem;
    color: var(--muted);
    font-weight: 300;
    letter-spacing: 0.05em;
}

/* Metric cards */
.metric-row { display: flex; gap: 1rem; margin: 1rem 0; }
.metric-card {
    flex: 1;
    background: var(--surface2);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    position: relative;
}
.metric-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 0.4rem;
}
.metric-value {
    font-family: 'DM Mono', monospace;
    font-size: 1.6rem;
    font-weight: 500;
    color: var(--accent);
}
.metric-sub {
    font-size: 0.72rem;
    color: var(--muted);
    margin-top: 0.2rem;
}

/* Section headers */
.section-header {
    font-family: 'DM Serif Display', serif;
    font-size: 1.4rem;
    color: var(--text);
    border-left: 3px solid var(--accent);
    padding-left: 0.8rem;
    margin: 1.5rem 0 1rem 0;
}

/* Prediction box */
.prediction-box {
    background: linear-gradient(135deg, #0d1a10, #111318);
    border: 1px solid var(--accent2);
    border-radius: 14px;
    padding: 2rem;
    text-align: center;
    box-shadow: 0 0 40px rgba(74,240,160,0.08);
}
.pred-label { font-size: 0.75rem; letter-spacing: 0.15em; color: var(--muted); text-transform: uppercase; }
.pred-value {
    font-family: 'DM Serif Display', serif;
    font-size: 3.5rem;
    color: var(--accent2);
    line-height: 1.1;
    margin: 0.3rem 0;
}
.pred-range { font-size: 0.85rem; color: var(--muted); font-family: 'DM Mono', monospace; }

/* Sticker */
.badge {
    display: inline-block;
    background: var(--accent);
    color: #000;
    font-size: 0.65rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    border-radius: 4px;
    padding: 2px 8px;
    margin-left: 0.5rem;
    vertical-align: middle;
}

/* Slider labels */
.stSlider label { color: var(--text) !important; font-size: 0.85rem !important; }
.stSelectbox label { color: var(--text) !important; }

/* Buttons */
.stButton > button {
    background: var(--accent) !important;
    color: #000 !important;
    font-weight: 700 !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 0.6rem 2rem !important;
    font-family: 'DM Sans', sans-serif !important;
    letter-spacing: 0.05em !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: #ffd060 !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 16px rgba(240,192,64,0.3) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--muted) !important;
    border-bottom: 2px solid transparent !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom-color: var(--accent) !important;
}

/* Expander */
.streamlit-expanderHeader { color: var(--text) !important; }

/* Info/success boxes */
.info-strip {
    background: var(--surface2);
    border-left: 3px solid var(--accent);
    border-radius: 0 8px 8px 0;
    padding: 0.8rem 1rem;
    font-size: 0.85rem;
    color: var(--muted);
    margin: 0.5rem 0;
}
</style>
""", unsafe_allow_html=True)


# ─── Data Generation ─────────────────────────────────────────────────────────
@st.cache_data
def generate_data(n=800, seed=42):
    np.random.seed(seed)
    months = np.arange(1, n + 1)

    marketing_spend   = np.random.uniform(5000, 80000, n)
    employees         = np.random.randint(5, 200, n)
    customer_count    = np.random.randint(100, 10000, n)
    avg_order_value   = np.random.uniform(20, 500, n)
    repeat_rate       = np.random.uniform(0.1, 0.9, n)
    website_traffic   = np.random.randint(500, 100000, n)
    conversion_rate   = np.random.uniform(0.01, 0.15, n)
    social_followers  = np.random.randint(100, 500000, n)
    nps_score         = np.random.uniform(0, 100, n)
    seasonality       = np.sin(months * 2 * np.pi / 12) * 15000

    revenue = (
        marketing_spend * 3.2
        + employees * 4500
        + customer_count * avg_order_value * (0.4 + repeat_rate * 0.6)
        + website_traffic * conversion_rate * avg_order_value * 0.8
        + social_followers * 0.05
        + nps_score * 800
        + seasonality
        + np.random.normal(0, 20000, n)
    )

    df = pd.DataFrame({
        "Marketing Spend ($)":   marketing_spend,
        "Employees":             employees,
        "Customer Count":        customer_count,
        "Avg Order Value ($)":   avg_order_value,
        "Repeat Rate":           repeat_rate,
        "Website Traffic":       website_traffic,
        "Conversion Rate":       conversion_rate,
        "Social Followers":      social_followers,
        "NPS Score":             nps_score,
        "Revenue ($)":           np.clip(revenue, 0, None)
    })
    return df


# ─── Model Training ──────────────────────────────────────────────────────────
@st.cache_resource
def train_models(df):
    features = [c for c in df.columns if c != "Revenue ($)"]
    X = df[features]
    y = df["Revenue ($)"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    models = {
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.08, random_state=42),
        "Random Forest":     RandomForestRegressor(n_estimators=150, random_state=42),
        "Ridge Regression":  Ridge(alpha=1.0),
        "Linear Regression": LinearRegression(),
    }

    results = {}
    for name, model in models.items():
        if name in ["Ridge Regression", "Linear Regression"]:
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)
            cv_scores = cross_val_score(model, scaler.transform(X), y, cv=5, scoring="r2")
        else:
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            cv_scores = cross_val_score(model, X, y, cv=5, scoring="r2")

        results[name] = {
            "model":   model,
            "preds":   preds,
            "y_test":  y_test,
            "r2":      r2_score(y_test, preds),
            "mae":     mean_absolute_error(y_test, preds),
            "rmse":    np.sqrt(mean_squared_error(y_test, preds)),
            "cv_mean": cv_scores.mean(),
            "cv_std":  cv_scores.std(),
        }

    return results, scaler, features, X_train, X_test, y_train, y_test


# ─── Matplotlib Style ────────────────────────────────────────────────────────
def set_plot_style():
    plt.rcParams.update({
        "figure.facecolor":  "#111318",
        "axes.facecolor":    "#111318",
        "axes.edgecolor":    "#1f2330",
        "axes.labelcolor":   "#9ca3af",
        "xtick.color":       "#9ca3af",
        "ytick.color":       "#9ca3af",
        "grid.color":        "#1f2330",
        "text.color":        "#e8eaf0",
        "font.family":       "monospace",
    })


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN APP
# ═══════════════════════════════════════════════════════════════════════════
df = generate_data()
model_results, scaler, features, X_train, X_test, y_train, y_test = train_models(df)

# Best model by CV R²
best_model_name = max(model_results, key=lambda k: model_results[k]["cv_mean"])
best = model_results[best_model_name]

# ─── Hero ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">Revenue Oracle</div>
  <div class="hero-sub">REAL-TIME BUSINESS REVENUE PREDICTION · POWERED BY MACHINE LEARNING</div>
</div>
""", unsafe_allow_html=True)

# ─── Top KPI Strip ───────────────────────────────────────────────────────────
b = model_results[best_model_name]
st.markdown(f"""
<div class="metric-row">
  <div class="metric-card">
    <div class="metric-label">Best Model</div>
    <div class="metric-value" style="font-size:1.1rem; padding-top:0.3rem;">{best_model_name}</div>
    <div class="metric-sub">Auto-selected by CV R²</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">R² Score</div>
    <div class="metric-value">{b['r2']:.4f}</div>
    <div class="metric-sub">Variance explained</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">MAE</div>
    <div class="metric-value">${b['mae']:,.0f}</div>
    <div class="metric-sub">Mean absolute error</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">RMSE</div>
    <div class="metric-value">${b['rmse']:,.0f}</div>
    <div class="metric-sub">Root mean squared error</div>
  </div>
  <div class="metric-card">
    <div class="metric-label">Training Size</div>
    <div class="metric-value">{len(X_train)}</div>
    <div class="metric-sub">Samples used</div>
  </div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar: Predict ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎯 Predict Revenue")
    st.markdown('<div class="info-strip">Adjust your business metrics below to get an instant revenue prediction.</div>', unsafe_allow_html=True)
    st.markdown("---")

    marketing  = st.slider("Marketing Spend ($)",   5000,  80000, 30000, step=500)
    employees  = st.slider("Employees",             5,     200,   50)
    customers  = st.slider("Customer Count",        100,   10000, 3000, step=100)
    aov        = st.slider("Avg Order Value ($)",   20,    500,   120)
    repeat     = st.slider("Repeat Purchase Rate",  0.1,   0.9,   0.4, step=0.01)
    traffic    = st.slider("Website Traffic",       500,   100000,25000, step=500)
    conv       = st.slider("Conversion Rate",       0.01,  0.15,  0.05, step=0.001, format="%.3f")
    social     = st.slider("Social Followers",      100,   500000,50000, step=1000)
    nps        = st.slider("NPS Score",             0,     100,   60)

    st.markdown("---")
    sel_model  = st.selectbox("Model", list(model_results.keys()), index=list(model_results.keys()).index(best_model_name))
    predict_btn = st.button("⚡ Predict Revenue")

# ─── Prediction ──────────────────────────────────────────────────────────────
input_arr = np.array([[marketing, employees, customers, aov, repeat, traffic, conv, social, nps]])
sel = model_results[sel_model]
if sel_model in ["Ridge Regression", "Linear Regression"]:
    pred = sel["model"].predict(scaler.transform(input_arr))[0]
else:
    pred = sel["model"].predict(input_arr)[0]
pred = max(pred, 0)
margin = sel["mae"]

col_pred, col_info = st.columns([1, 1])
with col_pred:
    st.markdown('<div class="section-header">Live Prediction</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="prediction-box">
      <div class="pred-label">Predicted Monthly Revenue</div>
      <div class="pred-value">${pred:,.0f}</div>
      <div class="pred-range">± ${margin:,.0f} confidence (MAE bound)</div>
      <br>
      <div style="font-size:0.72rem; color:#6b7280;">Using: {sel_model}</div>
    </div>
    """, unsafe_allow_html=True)

with col_info:
    st.markdown('<div class="section-header">Input Summary</div>', unsafe_allow_html=True)
    summary = pd.DataFrame({
        "Metric": ["Marketing Spend", "Employees", "Customers", "Avg Order Value", "Repeat Rate", "Web Traffic", "Conversion Rate", "Social Followers", "NPS Score"],
        "Value":  [f"${marketing:,}", employees, f"{customers:,}", f"${aov}", f"{repeat:.0%}", f"{traffic:,}", f"{conv:.1%}", f"{social:,}", nps]
    })
    st.dataframe(summary, hide_index=True, use_container_width=True)

# ─── Tabs ────────────────────────────────────────────────────────────────────
set_plot_style()
tab1, tab2, tab3, tab4 = st.tabs(["📊 Model Comparison", "🔍 Feature Importance", "📈 Actual vs Predicted", "🗂 Dataset"])

# TAB 1: Model Comparison
with tab1:
    st.markdown('<div class="section-header">Model Performance Comparison</div>', unsafe_allow_html=True)
    comp_df = pd.DataFrame([
        {"Model": k, "R²": v["r2"], "MAE ($)": int(v["mae"]), "RMSE ($)": int(v["rmse"]), "CV R² Mean": round(v["cv_mean"], 4), "CV Std": round(v["cv_std"], 4)}
        for k, v in model_results.items()
    ]).sort_values("R²", ascending=False).reset_index(drop=True)
    st.dataframe(comp_df, hide_index=True, use_container_width=True)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    colors = ["#f0c040" if m == best_model_name else "#2a2f3e" for m in comp_df["Model"]]
    border = ["#f0c040" if m == best_model_name else "#3a4050" for m in comp_df["Model"]]

    for ax, col, ylabel in zip(axes, ["R²", "MAE ($)", "RMSE ($)"], ["R² Score", "MAE ($)", "RMSE ($)"]):
        bars = ax.bar(comp_df["Model"], comp_df[col], color=colors, edgecolor=border, linewidth=1.2, width=0.55)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(col, fontsize=10, color="#e8eaf0", pad=8)
        ax.tick_params(axis='x', rotation=15, labelsize=7)
        ax.grid(axis='y', alpha=0.3)
        for bar, val in zip(bars, comp_df[col]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() * 1.01,
                    f"{val:.4f}" if col == "R²" else f"${int(val):,}", ha='center', va='bottom', fontsize=7, color="#9ca3af")

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# TAB 2: Feature Importance
with tab2:
    st.markdown('<div class="section-header">Feature Importance</div>', unsafe_allow_html=True)
    if sel_model in ["Gradient Boosting", "Random Forest"]:
        imp = model_results[sel_model]["model"].feature_importances_
        fi_df = pd.DataFrame({"Feature": features, "Importance": imp}).sort_values("Importance", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        bars = ax.barh(fi_df["Feature"], fi_df["Importance"], color="#1f2a1a", edgecolor="#4af0a0", linewidth=1.0)
        for bar, val in zip(bars, fi_df["Importance"]):
            bar.set_facecolor("#0d1a10" if val < fi_df["Importance"].median() else "#1a2e1a")
        ax.set_xlabel("Importance Score", fontsize=9)
        ax.set_title(f"Feature Importance — {sel_model}", fontsize=11, color="#e8eaf0")
        ax.grid(axis='x', alpha=0.25)
        st.pyplot(fig)
        plt.close()
    else:
        coef = model_results[sel_model]["model"].coef_
        fi_df = pd.DataFrame({"Feature": features, "Coefficient": coef}).sort_values("Coefficient", ascending=True)
        fig, ax = plt.subplots(figsize=(10, 5))
        colors_c = ["#f06060" if c < 0 else "#4af0a0" for c in fi_df["Coefficient"]]
        ax.barh(fi_df["Feature"], fi_df["Coefficient"], color=colors_c, edgecolor="#2a2f3e", linewidth=0.8)
        ax.axvline(0, color="#6b7280", linewidth=1)
        ax.set_xlabel("Coefficient", fontsize=9)
        ax.set_title(f"Coefficients — {sel_model}", fontsize=11, color="#e8eaf0")
        ax.grid(axis='x', alpha=0.25)
        st.pyplot(fig)
        plt.close()

    # Correlation heatmap
    st.markdown('<div class="section-header">Feature Correlation Matrix</div>', unsafe_allow_html=True)
    corr = df.corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="YlOrBr",
                ax=ax, linewidths=0.5, linecolor="#1f2330",
                annot_kws={"size": 7}, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation Heatmap", fontsize=11, color="#e8eaf0", pad=12)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# TAB 3: Actual vs Predicted
with tab3:
    st.markdown('<div class="section-header">Actual vs Predicted Revenue</div>', unsafe_allow_html=True)
    m = model_results[sel_model]
    y_t, y_p = m["y_test"].values, m["preds"]
    residuals = y_t - y_p

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Scatter
    ax = axes[0]
    sc = ax.scatter(y_t, y_p, alpha=0.45, s=20, c=np.abs(residuals), cmap="RdYlGn_r", edgecolors="none")
    lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
    ax.plot(lims, lims, "w--", linewidth=1.2, alpha=0.6, label="Perfect fit")
    ax.set_xlabel("Actual Revenue ($)", fontsize=9)
    ax.set_ylabel("Predicted Revenue ($)", fontsize=9)
    ax.set_title("Actual vs Predicted", fontsize=10, color="#e8eaf0")
    ax.legend(fontsize=8)
    plt.colorbar(sc, ax=ax, label="Absolute Error")

    # Residuals
    ax2 = axes[1]
    ax2.scatter(y_p, residuals, alpha=0.4, s=20, color="#f0c040", edgecolors="none")
    ax2.axhline(0, color="#4af0a0", linewidth=1.2, linestyle="--")
    ax2.set_xlabel("Predicted Revenue ($)", fontsize=9)
    ax2.set_ylabel("Residual ($)", fontsize=9)
    ax2.set_title("Residual Plot", fontsize=10, color="#e8eaf0")
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    # Distribution of residuals
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.hist(residuals, bins=40, color="#f0c040", edgecolor="#0a0c10", alpha=0.85)
    ax.axvline(residuals.mean(), color="#4af0a0", linewidth=1.5, linestyle="--", label=f"Mean: ${residuals.mean():,.0f}")
    ax.set_xlabel("Residual ($)", fontsize=9)
    ax.set_ylabel("Count", fontsize=9)
    ax.set_title("Residual Distribution", fontsize=10, color="#e8eaf0")
    ax.legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# TAB 4: Dataset
with tab4:
    st.markdown('<div class="section-header">Synthetic Dataset</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    c1.metric("Total Records", len(df))
    c2.metric("Features", len(features))
    st.dataframe(df.head(100).style.format({
        "Marketing Spend ($)":   "${:,.0f}",
        "Avg Order Value ($)":   "${:,.0f}",
        "Revenue ($)":           "${:,.0f}",
        "Repeat Rate":           "{:.2f}",
        "Conversion Rate":       "{:.4f}",
    }), use_container_width=True)

    st.markdown('<div class="section-header">Descriptive Statistics</div>', unsafe_allow_html=True)
    st.dataframe(df.describe().style.format("{:,.2f}"), use_container_width=True)

# ─── Footer ──────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown('<div style="text-align:center; color:#6b7280; font-size:0.75rem; letter-spacing:0.08em;">REVENUE ORACLE · Built with Streamlit & scikit-learn · Synthetic Data for Demo Purposes</div>', unsafe_allow_html=True)
