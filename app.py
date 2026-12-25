import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# Load from Streamlit Cloud Secrets if running in deployment
if hasattr(st, "secrets"):
    try:
        if "GEMINI_API_KEY" in st.secrets and not os.environ.get("GEMINI_API_KEY"):
            os.environ["GEMINI_API_KEY"] = str(st.secrets["GEMINI_API_KEY"]).strip()
        if "GEMINI_MODEL" in st.secrets and not os.environ.get("GEMINI_MODEL"):
            os.environ["GEMINI_MODEL"] = str(st.secrets["GEMINI_MODEL"]).strip()
    except Exception:
        pass

# ============================================================
# ENGINE & LLM MODULE IMPORTS
# ============================================================

from engine.anomaly_detector import detect_kpi_anomalies
from engine.root_cause import (
    clean_feature_name,
    analyze_feature_importance,
    analyze_segment_churn,
    extract_evidence_insights,
    derive_recommended_intervention
)
from engine.confidence import calculate_confidence_score
from engine.persona import get_persona_config
from engine.recommendations import generate_recommendations
from engine.explainability import (
    build_shap_explainer,
    global_shap_importance,
    explain_single_customer,
    encode_customer_row,
    SHAP_AVAILABLE
)
from engine.report import generate_html_report
from engine.scoring import (
    active_watchlist,
    build_logreg_model,
    build_xgb_model,
    cross_validate_models,
    describe_benchmark,
    encode_features,
    simulate_contract_conversion,
    threshold_metrics,
    with_one_year_contract
)
from llm.narrative import generate_narrative
from llm.chat_assistant import answer_question


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="WhyGraph",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# CUSTOM CSS & PERSONA THEMING
# ============================================================

st.markdown("""
<style>

/* Main Container Spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2.5rem;
}

/* Titles & Section Headers */
.main-title {
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 0;
    letter-spacing: -0.5px;
    color: var(--text-color, inherit) !important;
}

.subtitle {
    font-size: 17px;
    color: var(--text-color, inherit) !important;
    opacity: 0.85;
    margin-bottom: 24px;
}

.section-title {
    font-size: 24px;
    font-weight: 700;
    margin-top: 28px;
    margin-bottom: 14px;
    color: var(--text-color, inherit) !important;
}

.confidence-text {
    font-size: 16px;
    font-weight: 600;
    color: var(--text-color, inherit) !important;
    margin-bottom: 10px;
}

/* KPI Cards */
.kpi-card {
    background-color: var(--secondary-background-color, rgba(128, 128, 128, 0.08));
    border: 1px solid rgba(128, 128, 128, 0.2);
    border-radius: 10px;
    padding: 16px 20px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
.kpi-card, .kpi-card * {
    color: var(--text-color, inherit) !important;
}

/* Insight Cards (WhyGraph Explanation) */
.insight-card {
    padding: 22px;
    border-radius: 12px;
    background: rgba(139, 0, 255, 0.08);
    border: 1px solid rgba(139, 0, 255, 0.25);
    border-left: 5px solid #8b00ff;
    margin-top: 14px;
    margin-bottom: 20px;
}
.insight-card, .insight-card * {
    color: var(--text-color, inherit) !important;
}

/* Evidence Cards (Segment Evidence) */
.evidence-card {
    padding: 16px 20px;
    border-radius: 10px;
    background: rgba(59, 130, 246, 0.08);
    border: 1px solid rgba(59, 130, 246, 0.25);
    border-left: 4px solid #3b82f6;
    margin-bottom: 12px;
    box-shadow: 0 1px 2px rgba(0,0,0,0.03);
}
.evidence-card, .evidence-card * {
    color: var(--text-color, inherit) !important;
}

/* Action Cards (Recommended Actions) */
.action-card {
    padding: 18px 22px;
    border-radius: 10px;
    background: rgba(37, 99, 235, 0.08);
    border: 1px solid rgba(37, 99, 235, 0.25);
    border-left: 5px solid #2563eb;
    margin-bottom: 12px;
}
.action-card, .action-card * {
    color: var(--text-color, inherit) !important;
}

/* Simulator Box (Executive Retention & Revenue Recovery Simulator) */
.simulator-box {
    padding: 22px;
    border-radius: 12px;
    background: rgba(22, 163, 74, 0.08);
    border: 1px solid rgba(22, 163, 74, 0.25);
    border-left: 5px solid #16a34a;
    margin-top: 15px;
    margin-bottom: 25px;
}
.simulator-box, .simulator-box * {
    color: var(--text-color, inherit) !important;
}

/* Confusion Matrix Boxes */
.cm-box {
    padding: 16px;
    border-radius: 8px;
    text-align: center;
    font-weight: 600;
}
.cm-box, .cm-box * {
    color: var(--text-color, inherit) !important;
}

.cm-tp { background: rgba(34, 197, 94, 0.15); border: 1px solid #86efac; }
.cm-fp { background: rgba(234, 179, 8, 0.15); border: 1px solid #fde047; }
.cm-tn { background: rgba(14, 165, 233, 0.15); border: 1px solid #7dd3fc; }
.cm-fn { background: rgba(239, 68, 68, 0.15); border: 1px solid #fca5a5; }

/* Badge Tags */
.badge-tag {
    display: inline-block;
    padding: 3px 8px;
    border-radius: 4px;
    font-size: 12px;
    font-weight: 600;
    background: rgba(128, 128, 128, 0.2);
    margin-bottom: 6px;
}
.badge-tag, .badge-tag * {
    color: var(--text-color, inherit) !important;
}

/* Dark Theme Specific Enhancements */
@media (prefers-color-scheme: dark) {
    .action-card {
        background: rgba(37, 99, 235, 0.22) !important;
        border-left: 5px solid #60a5fa !important;
    }
    .simulator-box {
        background: rgba(22, 163, 74, 0.22) !important;
        border-left: 5px solid #4ade80 !important;
    }
    .insight-card {
        background: rgba(139, 0, 255, 0.22) !important;
        border-left: 5px solid #c084fc !important;
    }
    .evidence-card {
        background: rgba(59, 130, 246, 0.18) !important;
        border-left: 4px solid #60a5fa !important;
    }
    .cm-tp { background: rgba(34, 197, 94, 0.25) !important; border: 1px solid #047857; }
    .cm-fp { background: rgba(234, 179, 8, 0.25) !important; border: 1px solid #b45309; }
    .cm-tn { background: rgba(14, 165, 233, 0.25) !important; border: 1px solid #0284c7; }
    .cm-fn { background: rgba(239, 68, 68, 0.25) !important; border: 1px solid #b91c1c; }
}

[data-theme="dark"] .action-card {
    background: rgba(37, 99, 235, 0.22) !important;
    border-left: 5px solid #60a5fa !important;
}

[data-theme="dark"] .simulator-box {
    background: rgba(22, 163, 74, 0.22) !important;
    border-left: 5px solid #4ade80 !important;
}

[data-theme="dark"] .insight-card {
    background: rgba(139, 0, 255, 0.22) !important;
    border-left: 5px solid #c084fc !important;
}

[data-theme="dark"] .evidence-card {
    background: rgba(59, 130, 246, 0.18) !important;
    border-left: 4px solid #60a5fa !important;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# LOAD DATA
# ============================================================

DATA_PATH = "data/Telco-Customer-Churn.csv"


@st.cache_data
def load_data():

    df = pd.read_csv(DATA_PATH)

    # Convert TotalCharges to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"],
            errors="coerce"
        )

    # Remove missing rows
    df = df.dropna().copy()

    return df


try:
    df = load_data()

except Exception as e:

    st.error(
        "Dataset could not be loaded. "
        "Make sure data/Telco-Customer-Churn.csv exists."
    )

    st.code(str(e))

    st.stop()


# ============================================================
# TARGET PREPARATION
# ============================================================

if "Churn" not in df.columns:

    st.error("Churn column was not found in the dataset.")
    st.stop()


df["Churn_Flag"] = (
    df["Churn"]
    .astype(str)
    .str.strip()
    .str.lower()
    .map({
        "yes": 1,
        "no": 0
    })
)

df = df.dropna(subset=["Churn_Flag"]).copy()

df["Churn_Flag"] = df["Churn_Flag"].astype(int)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.title("WhyGraph Controls")

persona = st.sidebar.selectbox(
    "Select Persona",
    [
        "Executive",
        "Business Analyst",
        "Customer Success"
    ]
)

st.sidebar.divider()

st.sidebar.subheader("Model Settings")

decision_threshold = st.sidebar.slider(
    "Decision Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    key="decision_threshold",
    help=(
        "Customers at or above this churn probability are flagged. Lower it to catch more "
        "churners (higher recall) at the cost of more false alarms (lower precision)."
    )
)

st.sidebar.divider()

st.sidebar.subheader("Dashboard Sections")

show_customer_data = st.sidebar.checkbox(
    "Business Health & KPIs",
    value=True
)

show_prediction_model = st.sidebar.checkbox(
    "Prediction Intelligence",
    value=True
)

show_segment_evidence = st.sidebar.checkbox(
    "Root Cause & Evidence",
    value=True
)

show_whatif = st.sidebar.checkbox(
    "What-If Risk Explorer",
    value=True
)

show_chat = st.sidebar.checkbox(
    "Ask WhyGraph (AI Assistant)",
    value=True
)

st.sidebar.divider()

# API Configuration & Engine Status
st.sidebar.subheader("AI Engine Configuration")

user_api_key_input = st.sidebar.text_input(
    "Gemini API Key",
    value="",
    type="password",
    placeholder="Paste your Gemini API key...",
    help="Your API key is only stored in temporary server memory for your active browser session. It is never logged, saved, or exposed."
)

# Resolution priority: user-entered key in UI > environment variable (.env) > Streamlit secrets
active_api_key = user_api_key_input.strip() if user_api_key_input.strip() else os.environ.get("GEMINI_API_KEY", "").strip()
if not active_api_key and hasattr(st, "secrets"):
    try:
        if "GEMINI_API_KEY" in st.secrets:
            active_api_key = str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass

selected_model = st.sidebar.selectbox(
    "Gemini Model",
    ["gemini-3.6-flash", "gemini-3.5-flash"],
    index=0,
    help="Select the Gemini model for narrative and assistant generation."
)
os.environ["GEMINI_MODEL"] = selected_model

st.sidebar.subheader("AI Engine Status")
if active_api_key:
    st.sidebar.success("✨ Gemini API connected")
else:
    st.sidebar.warning("⚠️ Gemini API key required for AI narratives & assistant. Paste your Gemini key above.")
if SHAP_AVAILABLE:
    st.sidebar.success("🧬 SHAP explainability enabled — root-cause and what-if explanations use real Shapley values.")
else:
    st.sidebar.warning("🧬 shap not installed — falling back to correlation-based directional impact.")

st.sidebar.divider()

st.sidebar.subheader("Data Quality")
st.sidebar.caption(
    f"{len(df):,} clean records after removing missing/invalid rows. "
    f"Class balance: {df['Churn_Flag'].mean()*100:.1f}% churned / "
    f"{(1 - df['Churn_Flag'].mean())*100:.1f}% retained."
)

st.sidebar.divider()

st.sidebar.caption(
    "WhyGraph converts business signals into "
    "evidence-backed explanations and actions."
)


# ============================================================
# HEADER & PERSONA CONFIG
# ============================================================

persona_config = get_persona_config(persona)

st.markdown(
    '<div class="main-title">WhyGraph</div>',
    unsafe_allow_html=True
)

st.markdown(
    f'<div class="subtitle">'
    f'AI-powered KPI Intelligence → Root Cause → Action | <b>{persona_config["title_suffix"]}</b>'
    f'</div>',
    unsafe_allow_html=True
)

st.info(f"**{persona} View** — {persona_config['focus']}")


# ============================================================
# MODEL TRAINING & CONFUSION MATRIX
# ============================================================

@st.cache_resource
def train_model(data):

    X = encode_features(data)
    y = data["Churn_Flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = build_xgb_model().fit(X_train, y_train)
    logreg = build_logreg_model().fit(X_train, y_train)

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    # Score every customer with a model that never saw them in training, so the
    # watchlist and revenue at risk aren't inflated by memorized outcomes.
    cv = cross_validate_models(X, y, with_one_year_contract(X, data))

    risk_df = data.copy()
    risk_df["Churn_Probability"] = (cv["oof"] * 100).round(1)
    risk_df["Risk_Category"] = pd.cut(
        risk_df["Churn_Probability"],
        bins=[-1, 35, 65, 100],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )
    risk_df["Recommended_Intervention"] = risk_df.apply(derive_recommended_intervention, axis=1)

    # Real SHAP explainer for genuine (non-heuristic) feature attribution,
    # used for both the global driver view and the per-customer what-if explainer.
    shap_explainer = build_shap_explainer(model)

    return {
        "model": model,
        "importance": importance,
        "model_columns": X.columns,
        "risk_df": risk_df,
        "cv": cv,
        "y_test": y_test,
        "xgb_test_probs": model.predict_proba(X_test)[:, 1],
        "logreg_test_probs": logreg.predict_proba(X_test)[:, 1],
        "shap_explainer": shap_explainer,
        "shap_importance_df": global_shap_importance(shap_explainer, X, sample_size=1000)
    }


trained = train_model(df)
model = trained["model"]
importance = trained["importance"]
model_columns = trained["model_columns"]
risk_df = trained["risk_df"]
cv_res = trained["cv"]
shap_explainer = trained["shap_explainer"]
shap_importance_df = trained["shap_importance_df"]

# Holdout metrics at the threshold chosen in the sidebar
auc = roc_auc_score(trained["y_test"], trained["xgb_test_probs"])
cm_dict = threshold_metrics(trained["y_test"], trained["xgb_test_probs"], decision_threshold)
logreg_metrics = threshold_metrics(trained["y_test"], trained["logreg_test_probs"], decision_threshold)
recall = cm_dict["recall"]

# Confidence uses recall at a fixed 50% threshold: otherwise flagging more
# customers would raise "confidence" without any better evidence.
confidence_recall = threshold_metrics(trained["y_test"], trained["xgb_test_probs"], 0.5)["recall"]

benchmark = {
    "xgboost_auc": cv_res["xgboost_cv_auc"],
    "logreg_auc": cv_res["logreg_cv_auc"],
    "verdict": describe_benchmark(cv_res["xgboost_cv_auc"], cv_res["logreg_cv_auc"])
}

top_shap_feature = (
    clean_feature_name(shap_importance_df.iloc[0]["Feature"])
    if len(shap_importance_df) > 0 else "N/A"
)


# ============================================================
# BUSINESS HEALTH & KPI SIGNAL
# ============================================================

anomaly_res = detect_kpi_anomalies(df, cv_res["oof"])

if show_customer_data:

    st.markdown(
        '<div class="section-title">🩺 Business Health</div>',
        unsafe_allow_html=True
    )

    if persona == "Executive":
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            st.metric("Total Customers", f"{anomaly_res['total_customers']:,}")
        with c2:
            st.metric("Churn Rate", f"{anomaly_res['churn_rate']:.2f}%")
        with c3:
            st.metric("Churned Customers", f"{anomaly_res['churned_customers']:,}")
        with c4:
            st.metric(
                "Annual Revenue Lost",
                f"${anomaly_res['annual_revenue_lost']:,.0f}",
                help="Annualized charges of customers who have already churned."
            )
        with c5:
            st.metric(
                "Annual Revenue at Risk",
                f"${anomaly_res['annual_revenue_at_risk']:,.0f}",
                help="Active customers' annualized charges × their out-of-fold churn probability."
            )
    else:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Customers", f"{anomaly_res['total_customers']:,}")
        with c2:
            st.metric("Churn Rate", f"{anomaly_res['churn_rate']:.2f}%")
        with c3:
            st.metric("Churned Customers", f"{anomaly_res['churned_customers']:,}")
        with c4:
            st.metric("Avg Monthly Charge", f"${anomaly_res['avg_monthly_charge']:.2f}")

    st.markdown(
        '<div class="section-title">🔔 KPI Signal Detection</div>',
        unsafe_allow_html=True
    )

    if anomaly_res["status_level"] == "warning":
        st.warning(anomaly_res["message"])
    elif anomaly_res["status_level"] == "info":
        st.info(anomaly_res["message"])
    else:
        st.success(anomaly_res["message"])


# ============================================================
# PREDICTION INTELLIGENCE
# ============================================================

if show_prediction_model:

    st.markdown(
        '<div class="section-title">🎯 Prediction Intelligence</div>',
        unsafe_allow_html=True
    )

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("Model Architecture", "XGBoost Classifier")

    with m2:
        st.metric("ROC-AUC Score", f"{auc:.3f}")

    with m3:
        st.metric("Recall (Sensitivity)", f"{recall:.3f}")

    with m4:
        st.metric("Precision", f"{cm_dict['precision']:.3f}")

    st.caption(
        f"At the current {decision_threshold:.0%} decision threshold the model catches "
        f"{recall:.0%} of churners and misses {1 - recall:.0%}. Adjust it in the sidebar."
    )

    # Analyst View detailed ML diagnostics with Confusion Matrix
    if persona == "Business Analyst":
        with st.expander("🔍 Detailed Model Diagnostics & Confusion Matrix", expanded=True):
            st.write(f"**Validation Confusion Matrix (20% Test Holdout Set — {cm_dict['test_samples']:,} Samples)**")
            cm_col1, cm_col2, cm_col3, cm_col4 = st.columns(4)

            with cm_col1:
                st.markdown(
                    f'<div class="cm-box cm-tp">'
                    f'<div style="font-size:12px; text-transform:uppercase;">True Positives (TP)</div>'
                    f'<div style="font-size:24px; font-weight:800;">{cm_dict["tp"]:,}</div>'
                    f'<div style="font-size:11px;">Correctly Flagged Churn</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            with cm_col2:
                st.markdown(
                    f'<div class="cm-box cm-fp">'
                    f'<div style="font-size:12px; text-transform:uppercase;">False Positives (FP)</div>'
                    f'<div style="font-size:24px; font-weight:800;">{cm_dict["fp"]:,}</div>'
                    f'<div style="font-size:11px;">False Alarm Risk Calls</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            with cm_col3:
                st.markdown(
                    f'<div class="cm-box cm-tn">'
                    f'<div style="font-size:12px; text-transform:uppercase;">True Negatives (TN)</div>'
                    f'<div style="font-size:24px; font-weight:800;">{cm_dict["tn"]:,}</div>'
                    f'<div style="font-size:11px;">Correctly Retained</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            with cm_col4:
                st.markdown(
                    f'<div class="cm-box cm-fn">'
                    f'<div style="font-size:12px; text-transform:uppercase;">False Negatives (FN)</div>'
                    f'<div style="font-size:24px; font-weight:800;">{cm_dict["fn"]:,}</div>'
                    f'<div style="font-size:11px;">Uncaught Churn Risks</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )

            st.caption(
                f"Model Precision: **{cm_dict['precision']:.3f}** | Model Recall: **{recall:.3f}** | "
                f"Test Samples: **{cm_dict['test_samples']:,}**"
            )

        with st.expander("📊 Model Benchmarking — XGBoost vs Logistic Regression", expanded=False):
            st.write(
                f"{benchmark['verdict']}. ROC-AUC is the mean of 5 cross-validation folds; recall and "
                f"precision are on the holdout set at the current {decision_threshold:.0%} threshold."
            )
            bench_col1, bench_col2 = st.columns(2)
            with bench_col1:
                st.metric(
                    "XGBoost ROC-AUC (5-fold CV)", f"{benchmark['xgboost_auc']:.3f}",
                    delta=f"{benchmark['xgboost_auc'] - benchmark['logreg_auc']:+.3f} vs baseline"
                )
                st.metric("XGBoost Recall", f"{recall:.3f}")
                st.metric("XGBoost Precision", f"{cm_dict['precision']:.3f}")
            with bench_col2:
                st.metric("Logistic Regression ROC-AUC (5-fold CV)", f"{benchmark['logreg_auc']:.3f}")
                st.metric("Logistic Regression Recall", f"{logreg_metrics['recall']:.3f}")
                st.metric("Logistic Regression Precision", f"{logreg_metrics['precision']:.3f}")
            st.caption(
                "WhyGraph's scores and SHAP explanations use XGBoost. When the two models are tied, "
                "Logistic Regression is an equally valid and simpler choice."
            )


# ============================================================
# ROOT CAUSE ANALYSIS & SEGMENT SELECTION
# ============================================================

if show_segment_evidence:

    st.markdown(
        '<div class="section-title">🔍 Root Cause Correlator</div>',
        unsafe_allow_html=True
    )

    st.write(
        "WhyGraph combines predictive XGBoost feature drivers with "
        "customer segment metrics to isolate root causes."
    )

    # Clean feature importances
    top_features_df = analyze_feature_importance(importance, df, top_n=8)

    col_chart, col_impact = st.columns([3, 2])

    with col_chart:
        feature_chart = px.bar(
            top_features_df.sort_values("Importance"),
            x="Importance",
            y="Clean_Feature",
            orientation="h",
            title="Top Predictive Churn Drivers"
        )
        feature_chart.update_layout(
            height=380,
            yaxis_title="Feature Driver",
            xaxis_title="Importance Weight"
        )
        st.plotly_chart(
            feature_chart,
            use_container_width=True
        )

    with col_impact:
        st.write("**Feature Directional Risk Impact**")
        display_impact_df = top_features_df[["Clean_Feature", "Impact"]].rename(
            columns={"Clean_Feature": "Feature", "Impact": "Risk Direction"}
        )
        st.dataframe(
            display_impact_df,
            hide_index=True,
            use_container_width=True
        )

    # ------------------------------------------------------------
    # Real SHAP-based explainability (not a correlation heuristic)
    # ------------------------------------------------------------
    with st.expander("🧬 Explainable AI — SHAP Value Breakdown", expanded=(persona == "Business Analyst")):
        if SHAP_AVAILABLE and len(shap_importance_df) > 0:
            st.write(
                "Unlike the importance chart above (which only ranks *how often* XGBoost splits on a "
                "feature), these are actual Shapley values — how far each feature moves an individual "
                "customer's predicted churn risk, and in which direction, computed with "
                "`shap.TreeExplainer` over a 1,000-customer sample."
            )
            shap_top = shap_importance_df.head(10).copy()
            shap_top["Clean_Feature"] = shap_top["Feature"].apply(clean_feature_name)
            direction_colors = {"raises": "#dc2626", "lowers": "#16a34a", "mixed": "#9ca3af"}

            shap_fig = go.Figure(go.Bar(
                x=shap_top["Mean_Abs_SHAP"][::-1],
                y=shap_top["Clean_Feature"][::-1],
                orientation="h",
                marker_color=shap_top["Direction"].map(direction_colors)[::-1]
            ))
            shap_fig.update_layout(
                title="Mean |SHAP value| — real Shapley feature attribution",
                height=380,
                xaxis_title="Mean |SHAP value| (impact on churn log-odds)",
                yaxis_title=""
            )
            st.plotly_chart(shap_fig, use_container_width=True)
            st.caption(
                "Bar color shows what having the feature, or more of it, does (red = raises churn risk, "
                "green = lowers it, grey = no clear direction), based on the correlation between feature "
                "value and SHAP value. Bar length shows how strongly the feature moves the prediction."
            )
        else:
            st.info(
                "shap is not installed in this environment, so this panel is falling back to the "
                "correlation-based directional impact shown on the left."
            )

    # Segment Analysis Selection
    segment_options = [
        "Contract",
        "PaymentMethod",
        "InternetService",
        "TechSupport",
        "OnlineSecurity",
        "SeniorCitizen"
    ]

    available_segments = [
        col for col in segment_options if col in df.columns
    ]

    selected_segment = st.selectbox(
        "Investigate customer segment dimension",
        available_segments
    )

    seg_res = analyze_segment_churn(df, selected_segment)
    segment_data = seg_res["segment_df"]

    fig_segment = px.bar(
        segment_data,
        x=selected_segment,
        y="Churn_Rate",
        text="Churn_Rate",
        title=f"Churn Rate by {selected_segment}"
    )

    fig_segment.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    fig_segment.update_layout(
        yaxis_title="Churn Rate (%)",
        height=380
    )

    st.plotly_chart(
        fig_segment,
        use_container_width=True
    )

    # ============================================================
    # SPECIAL PERSONA INTERACTIVE FEATURES
    # ============================================================

    if persona == "Executive":
        st.markdown(
            '<div class="section-title">💡 Executive Strategy Simulator</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="simulator-box">'
            '<b>Executive Retention & Revenue Recovery Simulator</b><br>'
            '<span style="font-size:14px; opacity:0.85;">Simulate converting Month-to-Month customers to 1-Year contracts to project annual revenue kept. Active customers only.</span>',
            unsafe_allow_html=True
        )

        sim_col1, sim_col2 = st.columns([2, 3])

        with sim_col1:
            target_conversion = st.slider(
                "Convert Month-to-Month customers to 1-Year Contracts (%)",
                min_value=5,
                max_value=60,
                value=20,
                step=5
            )
            realized_share = st.slider(
                "Share of the modeled churn drop caused by the contract itself (%)",
                min_value=0,
                max_value=100,
                value=50,
                step=10,
                help=(
                    "Customers who choose longer contracts are often more loyal already, so switching "
                    "someone's contract rarely delivers the full modeled drop. 50% is a planning "
                    "assumption, not a measured value; replace it with an A/B test result."
                )
            )

        with sim_col2:
            sim = simulate_contract_conversion(
                df,
                cv_res["oof"],
                cv_res["oof_one_year"],
                conversion_rate=target_conversion / 100.0,
                realized_share=realized_share / 100.0
            )

            s1, s2, s3 = st.columns(3)
            with s1:
                st.metric("Converted Accounts", f"{sim['converted']:,}")
            with s2:
                st.metric("Est. Customers Retained", f"{sim['retained']:,.0f}")
            with s3:
                st.metric("Est. Annual Revenue Kept", f"${sim['annual_revenue_saved']:,.0f}")

            st.caption(
                f"Based on {sim['active_mtm_customers']:,} active month-to-month customers. With their other "
                f"attributes held fixed, the model scores them {sim['modeled_drop'] * 100:.1f} points lower on "
                f"a one-year contract; {realized_share}% of that is assumed to be causal. This is a "
                "correlation-based scenario, not a forecast, and excludes the cost of any discounts."
            )

        st.markdown('</div>', unsafe_allow_html=True)

    elif persona == "Customer Success":
        st.markdown(
            '<div class="section-title">📋 At-Risk Customer Watchlist & Interventions</div>',
            unsafe_allow_html=True
        )

        st.write("Active customers only, scored by models that never saw them in training (out-of-fold).")

        filter_col1, filter_col2 = st.columns([2, 3])

        with filter_col1:
            min_risk_pct = st.slider(
                "Minimum Churn Probability Filter (%)",
                min_value=10,
                max_value=90,
                value=int(round(decision_threshold * 100)),
                step=5,
                help="Starts at the sidebar's decision threshold."
            )

        with filter_col2:
            search_query = st.text_input("Search Customer ID", placeholder="e.g. 7590-VHVEG")

        filtered_watchlist = active_watchlist(risk_df, min_risk_pct)

        if search_query:
            filtered_watchlist = filtered_watchlist[
                filtered_watchlist["customerID"].astype(str).str.contains(search_query, case=False)
            ]

        cols_to_show = [
            "customerID",
            "Churn_Probability",
            "Risk_Category",
            "Recommended_Intervention",
            "Contract",
            "tenure",
            "MonthlyCharges",
            "PaymentMethod"
        ]
        cols_present = [c for c in cols_to_show if c in filtered_watchlist.columns]

        st.write(f"Showing **{len(filtered_watchlist):,}** active at-risk accounts matching filter (>= {min_risk_pct}% probability):")

        st.dataframe(
            filtered_watchlist[cols_present],
            hide_index=True,
            use_container_width=True,
            height=320
        )

        csv_data = filtered_watchlist[cols_present].to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Export At-Risk Customers & Interventions CSV",
            data=csv_data,
            file_name="whygraph_at_risk_customers_action_plan.csv",
            mime="text/csv"
        )


    # ============================================================
    # WHYGRAPH NARRATIVE & SPECIFIC EVIDENCE
    # ============================================================

    st.markdown(
        '<div class="section-title">💡 WhyGraph Explanation</div>',
        unsafe_allow_html=True
    )

    # Dynamic narrative generation
    narrative_res = generate_narrative(
        persona=persona,
        anomaly_info=anomaly_res,
        segment_info=seg_res,
        auc=auc,
        recall=recall,
        selected_dimension=selected_segment,
        threshold=decision_threshold,
        model_name=selected_model if 'selected_model' in locals() else None,
        api_key=active_api_key if 'active_api_key' in locals() else None
    )

    if not active_api_key:
        st.warning("⚠️ **Gemini API Key Required**: Enter your Gemini API key in the sidebar to generate AI narrative insights.")
    elif narrative_res.get("error"):
        st.error(f"❌ **Gemini Error**: {narrative_res['insight_body']}")
    else:
        st.markdown(
            f"""
            <div class="insight-card">
            <b>{narrative_res['insight_title']}</b>
            <br><br>
            {narrative_res['insight_body']}
            </div>
            """,
            unsafe_allow_html=True
        )
        st.caption(f"Generated by: {narrative_res.get('source', 'Gemini API')}")

    # Dynamic evidence extraction with structured category badges
    evidence_items = extract_evidence_insights(df, selected_segment)

    st.subheader("Segment Evidence")

    for item in evidence_items[:4]:
        st.markdown(
            f"""
            <div class="evidence-card">
            <div class="badge-tag">{item['badge']}</div><br>
            🔎 {item['text']}
            </div>
            """,
            unsafe_allow_html=True
        )

    # ============================================================
    # CONFIDENCE & AMBIGUITY CHECK
    # ============================================================

    conf_res = calculate_confidence_score(
        auc=auc,
        recall=confidence_recall,
        segment_gap=seg_res["gap"],
        total_samples=len(df)
    )

    st.subheader("Confidence Engine")

    st.progress(conf_res["confidence_pct"] / 100.0)

    st.markdown(
        f'<div class="confidence-text">{conf_res["confidence_pct"]}% Confidence — {conf_res["label"]}</div>',
        unsafe_allow_html=True
    )

    st.caption(conf_res["explanation"])

    st.subheader("Ambiguity Check")

    if seg_res["gap"] >= 15:
        st.success(
            "Strong segment separation detected. "
            "The evidence supports targeted intervention."
        )
    elif seg_res["gap"] >= 7:
        st.warning(
            "Moderate segment separation detected. "
            "Additional business signals should be checked before taking broad action."
        )
    else:
        st.info(
            "Evidence is relatively close across segments. "
            "WhyGraph recommends gathering additional signals before assigning a single root cause."
        )


# ============================================================
# WHAT-IF RISK EXPLORER (live SHAP-explained prediction)
# ============================================================

if show_whatif:

    st.markdown(
        '<div class="section-title">🧪 What-If Risk Explorer</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Build a hypothetical customer profile and get a live churn probability from the "
        "trained model, along with the specific factors driving that score."
    )

    wi_col1, wi_col2, wi_col3 = st.columns(3)

    with wi_col1:
        wi_contract = st.selectbox("Contract", sorted(df["Contract"].unique()) if "Contract" in df.columns else ["Month-to-month"])
        wi_tenure = st.slider("Tenure (months)", 0, 72, 6)
        wi_internet = st.selectbox("Internet Service", sorted(df["InternetService"].unique()) if "InternetService" in df.columns else ["Fiber optic"])

    with wi_col2:
        wi_monthly = st.slider("Monthly Charges ($)", 18.0, 120.0, 80.0)
        wi_payment = st.selectbox("Payment Method", sorted(df["PaymentMethod"].unique()) if "PaymentMethod" in df.columns else ["Electronic check"])
        wi_techsupport = st.selectbox("Tech Support", sorted(df["TechSupport"].unique()) if "TechSupport" in df.columns else ["No"])

    with wi_col3:
        wi_security = st.selectbox("Online Security", sorted(df["OnlineSecurity"].unique()) if "OnlineSecurity" in df.columns else ["No"])
        wi_senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        wi_paperless = st.selectbox("Paperless Billing", sorted(df["PaperlessBilling"].unique()) if "PaperlessBilling" in df.columns else ["Yes"])

    # Build the profile from the median/mode of every training column, then
    # override with the fields the user actually controls -- this keeps the
    # one-hot encoding aligned to the model's real training columns without
    # forcing the user to fill in every raw feature by hand.
    base_profile = {}
    for col in df.drop(columns=["Churn", "Churn_Flag", "customerID"], errors="ignore").columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            base_profile[col] = df[col].median()
        else:
            base_profile[col] = df[col].mode().iloc[0]

    base_profile.update({
        "Contract": wi_contract,
        "tenure": wi_tenure,
        "InternetService": wi_internet,
        "MonthlyCharges": wi_monthly,
        "PaymentMethod": wi_payment,
        "TechSupport": wi_techsupport,
        "OnlineSecurity": wi_security,
        "SeniorCitizen": wi_senior,
        "PaperlessBilling": wi_paperless,
        "TotalCharges": wi_monthly * max(wi_tenure, 1)
    })

    wi_row = encode_customer_row(base_profile, model_columns)
    wi_explanation = explain_single_customer(shap_explainer, model, wi_row, top_n=6, raw_profile=base_profile)
    wi_probability = wi_explanation["probability"] * 100

    st.markdown("<br>", unsafe_allow_html=True)
    res_col1, res_col2 = st.columns([1, 2])

    with res_col1:
        risk_color = "#dc2626" if wi_probability >= 65 else ("#d97706" if wi_probability >= 35 else "#16a34a")
        st.markdown(
            f'<div class="kpi-card" style="text-align:center;">'
            f'<div style="font-size:13px; opacity:0.8;">Predicted Churn Probability</div>'
            f'<div style="font-size:38px; font-weight:800; color:{risk_color};">{wi_probability:.1f}%</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    with res_col2:
        if wi_explanation["source"] == "shap" and wi_explanation["contributions"]:
            st.write("**Why this score — top contributing factors (real SHAP values):**")
            for c in wi_explanation["contributions"]:
                arrow = "🔴 ↑" if c["direction"] == "increases" else "🟢 ↓"
                st.markdown(
                    f"{arrow} **{clean_feature_name(c['feature'])}** "
                    f"({c['direction']} risk, SHAP = {c['shap_value']:+.3f})"
                )
        else:
            st.info(
                "SHAP is unavailable in this environment, so a per-factor breakdown can't be shown "
                "for this hypothetical customer — the probability above still comes from the live model."
            )


# ============================================================
# RECOMMENDED ACTIONS
# ============================================================

st.markdown(
    '<div class="section-title">📌 Recommended Actions</div>',
    unsafe_allow_html=True
)

if 'seg_res' not in locals():
    seg_res = analyze_segment_churn(df, "Contract")

actions = generate_recommendations(persona, seg_res, anomaly_res)

for i, action in enumerate(actions, 1):
    st.markdown(
        f"""
        <div class="action-card">
        <b>{i}. {action}</b>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# EXECUTIVE / PERSONA SUMMARY
# ============================================================

st.markdown(
    f'<div class="section-title">📑 {persona} Summary</div>',
    unsafe_allow_html=True
)

if 'narrative_res' not in locals():
    narrative_res = generate_narrative(
        persona=persona,
        anomaly_info=anomaly_res,
        segment_info=seg_res,
        auc=auc,
        recall=recall,
        selected_dimension="Contract",
        threshold=decision_threshold,
        model_name=selected_model if 'selected_model' in locals() else None,
        api_key=active_api_key if 'active_api_key' in locals() else None
    )

if not active_api_key:
    st.warning("⚠️ Enter your Gemini API key in the sidebar to generate the persona summary.")
elif narrative_res.get("error"):
    st.error(f"❌ {narrative_res['summary_text']}")
else:
    st.info(narrative_res["summary_text"])


# ============================================================
# EXPORT: SHAREABLE EXECUTIVE REPORT
# ============================================================

st.markdown(
    '<div class="section-title">📤 Export</div>',
    unsafe_allow_html=True
)

_report_evidence = evidence_items if "evidence_items" in locals() else extract_evidence_insights(df, "Contract")
_report_conf = conf_res if "conf_res" in locals() else calculate_confidence_score(auc, confidence_recall, seg_res.get("gap", 15.0), len(df))

report_html = generate_html_report(
    persona=persona,
    anomaly_info=anomaly_res,
    segment_info=seg_res,
    narrative=narrative_res,
    confidence=_report_conf,
    actions=actions,
    evidence_items=_report_evidence,
    auc=auc,
    recall=recall,
    top_feature=top_shap_feature,
    threshold=decision_threshold
)

st.download_button(
    label="📄 Download Executive Report (HTML)",
    data=report_html.encode("utf-8"),
    file_name=f"whygraph_{persona.lower().replace(' ', '_')}_report.html",
    mime="text/html",
    help="A self-contained, shareable one-pager summarizing this analysis — opens in any browser."
)


# ============================================================
# ASK WHYGRAPH — GROUNDED AI ASSISTANT
# ============================================================

if show_chat:

    st.markdown(
        '<div class="section-title">🤖 Ask WhyGraph</div>',
        unsafe_allow_html=True
    )
    st.write(
        "Ask a question about the current analysis in plain language. Answers are grounded in the "
        "metrics already computed above — nothing is invented."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    _active_segment = selected_segment if ("selected_segment" in locals() and show_segment_evidence) else "Contract"
    _active_seg_res = seg_res if ("seg_res" in locals() and show_segment_evidence) else analyze_segment_churn(df, "Contract")
    _active_evidence = evidence_items if ("evidence_items" in locals() and show_segment_evidence) else extract_evidence_insights(df, "Contract")

    top_shap_list = [
        clean_feature_name(r["Feature"]) for _, r in shap_importance_df.head(5).iterrows()
    ] if len(shap_importance_df) > 0 else [top_shap_feature]

    chat_context = {
        "persona": persona,
        "total_customers": anomaly_res["total_customers"],
        "churn_rate": anomaly_res["churn_rate"],
        "annual_revenue_lost": anomaly_res["annual_revenue_lost"],
        "annual_revenue_at_risk": anomaly_res["annual_revenue_at_risk"],
        "auc": auc,
        "threshold": decision_threshold,
        "recall": recall,
        "benchmark": benchmark,
        "selected_dimension": _active_segment,
        "highest_segment": _active_seg_res["highest_segment"],
        "highest_rate": _active_seg_res["highest_rate"],
        "lowest_segment": _active_seg_res["lowest_segment"],
        "lowest_rate": _active_seg_res["lowest_rate"],
        "top_feature": top_shap_feature,
        "top_shap_features": top_shap_list,
        "anomalous_segments": anomaly_res.get("anomalous_segments", []),
        "evidence_items": _active_evidence
    }

    suggestion_cols = st.columns(3)
    suggestions = [
        "Why is churn high?",
        "How much revenue is at risk?",
        "What should we do first?"
    ]
    clicked_suggestion = None
    for i, s in enumerate(suggestions):
        if suggestion_cols[i].button(s, key=f"suggest_{i}"):
            clicked_suggestion = s

    user_question = st.chat_input("Ask about churn drivers, revenue impact, confidence, or next steps...")
    final_question = clicked_suggestion or user_question

    if final_question:
        result = answer_question(
            final_question,
            chat_context,
            model_name=selected_model if 'selected_model' in locals() else None,
            api_key=active_api_key if 'active_api_key' in locals() else None
        )
        st.session_state.chat_history.append({
            "question": final_question,
            "answer": result["answer"],
            "source": result["source"]
        })

    for turn in reversed(st.session_state.chat_history[-6:]):
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"], unsafe_allow_html=True)
            st.caption(f"Source: {turn['source']}")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "WhyGraph | Metric_Minds | "
    "AI-powered KPI Intelligence-to-Action Engine"
)