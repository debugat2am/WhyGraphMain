import os
import streamlit as st
import pandas as pd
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
    except Exception:
        pass

# ============================================================
# ENGINE & LLM MODULE IMPORTS
# ============================================================

from engine.anomaly_detector import detect_kpi_anomalies
from engine.root_cause import (
    DIMENSION_LABELS,
    clean_feature_name,
    analyze_feature_importance,
    analyze_segment_churn,
    extract_evidence_insights,
    derive_recommended_intervention,
    segment_label,
    segment_phrase,
    strongest_segments
)
from engine.confidence import calculate_confidence_score
from engine.recommendations import generate_recommendations
from engine.explainability import (
    build_shap_explainer,
    global_shap_importance,
    explain_single_customer,
    encode_customer_row
)
from engine.report import generate_html_report
from engine.artifacts import ArtifactError, load_artifacts
from engine.data import load_customers
from engine.formatting import to_safe_html, to_safe_markdown
from engine.scoring import (
    DEFAULT_THRESHOLD,
    active_watchlist,
    describe_benchmark,
    encode_features,
    simulate_contract_conversion,
    threshold_metrics
)
from llm.narrative import generate_narrative, rule_based_narrative
from llm.chat_assistant import answer_question
from ui.charts import contribution_bars, driver_bars, segment_bars, why_graph
from ui.theme import current_palette, inject_css


# ============================================================
# PAGE
# ============================================================

st.set_page_config(page_title="WhyGraph", page_icon=":material/account_tree:", layout="wide")
palette = current_palette()
inject_css(palette)
CHART_CONFIG = {"displayModeBar": False, "scrollZoom": False}


@st.cache_data
def load_data():
    return load_customers()


try:
    df = load_data()
except Exception as e:
    st.error("Dataset could not be loaded. Make sure data/Telco-Customer-Churn.csv exists.")
    st.code(str(e))
    st.stop()


# ============================================================
# SETTINGS (SIDEBAR)
# ============================================================

GEMINI_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash"]

with st.sidebar:
    st.header("Settings")

    decision_threshold = st.slider(
        "Decision threshold",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_THRESHOLD,
        step=0.05,
        key="decision_threshold",
        help=(
            "Customers at or above this churn probability are flagged. Lower it to catch more "
            "churners (higher recall) at the cost of more false alarms (lower precision)."
        )
    )
    threshold_note = st.empty()

    st.subheader("AI answers (optional)")
    user_api_key = st.text_input(
        "Gemini API key",
        type="password",
        placeholder="Paste your key",
        help="Kept in server memory for this browser session only. The app never logs or saves it."
    ).strip()

    # A key typed here wins over the environment, then Streamlit secrets.
    active_api_key = user_api_key or os.environ.get("GEMINI_API_KEY", "").strip()

    # Passed to each call rather than stored in os.environ, which all users share.
    default_model = os.environ.get("GEMINI_MODEL", "").strip()
    selected_model = st.selectbox(
        "Gemini Model",
        GEMINI_MODELS,
        index=GEMINI_MODELS.index(default_model) if default_model in GEMINI_MODELS else 0
    )
    st.caption(
        "Key added. AI summaries and the Ask tab are on." if active_api_key
        else "Without a key, insights come from built-in rules and the Ask tab is off."
    )

    st.subheader("About the data")
    st.caption(
        f"IBM Telco sample: {len(df):,} customers, {df['Churn_Flag'].mean() * 100:.1f}% churned. "
        "Rows with missing values are left out."
    )


# ============================================================
# SAVED MODEL & HOLDOUT METRICS
# ============================================================

@st.cache_resource(show_spinner="Loading the saved model...")
def load_model(data):
    """Loads what train.py saved; nothing is trained while the app runs."""

    artifacts = load_artifacts(data)
    model = artifacts["model"]
    X = encode_features(data)

    importance = pd.DataFrame({
        "Feature": X.columns,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    # Out-of-fold scores, so the watchlist and revenue at risk aren't inflated
    # by outcomes the model has already seen.
    risk_df = data.copy()
    risk_df["Churn_Probability"] = (artifacts["scores"]["oof"].values * 100).round(1)
    risk_df["Recommended_Intervention"] = risk_df.apply(derive_recommended_intervention, axis=1)

    shap_explainer = build_shap_explainer(model)

    return {
        **artifacts,
        "importance": importance,
        "model_columns": X.columns,
        "risk_df": risk_df,
        "shap_explainer": shap_explainer,
        "shap_importance_df": global_shap_importance(shap_explainer, X, sample_size=1000)
    }


try:
    trained = load_model(df)
except ArtifactError as e:
    st.error(f"{e} Run `python train.py` in the project folder, then reload this page.")
    st.stop()

scores = trained["scores"]
risk_df = trained["risk_df"]
shap_importance_df = trained["shap_importance_df"]

is_holdout = (scores["holdout"] == 1).values
y_holdout = df["Churn_Flag"].values[is_holdout]
xgb_probs = scores["xgb"].values[is_holdout]
logreg_probs = scores["logreg"].values[is_holdout]

# Holdout metrics at the threshold chosen in the sidebar
auc = roc_auc_score(y_holdout, xgb_probs)
xgb_metrics = threshold_metrics(y_holdout, xgb_probs, decision_threshold)
logreg_metrics = threshold_metrics(y_holdout, logreg_probs, decision_threshold)
recall = xgb_metrics["recall"]
threshold_note.caption(
    f"At {decision_threshold:.0%}, the model catches {recall:.0%} of churners, and "
    f"{xgb_metrics['precision']:.0%} of the customers it flags really do leave."
)

# Confidence uses recall at a fixed 50% threshold: otherwise flagging more
# customers would raise "confidence" without any better evidence.
confidence_recall = threshold_metrics(y_holdout, xgb_probs, 0.5)["recall"]

benchmark = {
    "xgboost_auc": trained["metrics"]["xgboost_cv_auc"],
    "logreg_auc": trained["metrics"]["logreg_cv_auc"],
    "verdict": describe_benchmark(trained["metrics"]["xgboost_cv_auc"], trained["metrics"]["logreg_cv_auc"])
}
top_shap_features = [clean_feature_name(f) for f in shap_importance_df["Feature"].head(5)]
top_shap_feature = top_shap_features[0] if top_shap_features else "N/A"


# ============================================================
# HEADER
# ============================================================

title_col, persona_col = st.columns([1, 1], vertical_alignment="center")
with title_col:
    st.markdown(
        '<div class="wg-wordmark">WhyGraph</div>'
        '<div class="wg-tagline">See why customers leave, and what to do about it</div>',
        unsafe_allow_html=True
    )
with persona_col:
    persona = st.segmented_control(
        "Viewing as",
        ["Executive", "Business Analyst", "Customer Success"],
        default="Executive",
        required=True,
        key="persona"
    )


# ============================================================
# ANALYSIS FOR THIS VIEW
# ============================================================

anomaly_res = detect_kpi_anomalies(df, scores["oof"])

# The picker is drawn in the "Why customers leave" tab, but the overview needs it first.
selected_segment = st.session_state.get("segment", "Contract")
dimension_name = DIMENSION_LABELS[selected_segment]
seg_res = analyze_segment_churn(df, selected_segment)
segment_data = seg_res["segment_df"]
for side in ("highest", "lowest"):
    value = seg_res[f"{side}_segment"]
    seg_res[f"{side}_segment"] = segment_label(selected_segment, value)
    seg_res[f"{side}_phrase"] = segment_phrase(selected_segment, value)

evidence_items = extract_evidence_insights(df, selected_segment)
actions = generate_recommendations(persona, seg_res, anomaly_res)
conf_res = calculate_confidence_score(
    auc=auc, recall=confidence_recall, segment_gap=seg_res["gap"], total_samples=len(df)
)

# Gemini's narrative if this session already generated one for exactly this
# view, otherwise the rule-based one.
narrative_key = (persona, selected_segment, decision_threshold, selected_model)
narrative_res = st.session_state.setdefault("narratives", {}).get(narrative_key) or rule_based_narrative(
    persona, anomaly_res, seg_res, recall, dimension_name, decision_threshold
)


# ============================================================
# TABS
# ============================================================

def show_overview():
    # Filled after the button, so a new AI summary replaces the headline straight away.
    finding = st.container()
    narrative = narrative_res

    if active_api_key and st.button("Rewrite with Gemini", help="Makes one Gemini API call for this view."):
        with st.spinner("Asking Gemini..."):
            result = generate_narrative(
                persona=persona,
                anomaly_info=anomaly_res,
                segment_info=seg_res,
                auc=auc,
                recall=recall,
                selected_dimension=dimension_name,
                threshold=decision_threshold,
                model_name=selected_model,
                api_key=active_api_key
            )
        if result.get("error"):
            st.error(f"Gemini request failed, so the built-in summary is still shown. {result['error']}")
        else:
            st.session_state.narratives[narrative_key] = narrative = result

    with finding:
        st.markdown(
            f'<div class="wg-finding"><h2>{to_safe_html(narrative["insight_title"])}</h2>'
            f'<p>{to_safe_html(narrative["insight_body"])}</p></div>',
            unsafe_allow_html=True
        )
        if "Gemini" in narrative["source"]:
            st.caption(f"Written by {narrative['source']}. Check key figures.")

    st.subheader("Where churn concentrates")
    st.markdown(why_graph(anomaly_res, strongest_segments(df)), unsafe_allow_html=True)
    st.caption(
        "The highest-churn group in each category. Thicker branches lost more customers. "
        "One customer can be in several groups, so the branches overlap."
    )

    if persona == "Executive":
        kpis = [
            ("Annual Revenue Lost", f"${anomaly_res['annual_revenue_lost']:,.0f}",
             "Annualized charges of customers who have already churned."),
            ("Annual Revenue at Risk", f"${anomaly_res['annual_revenue_at_risk']:,.0f}",
             "Active customers' annualized charges × their out-of-fold churn probability."),
            ("Active Customers", f"{anomaly_res['total_customers'] - anomaly_res['churned_customers']:,}", None)
        ]
    elif persona == "Business Analyst":
        kpis = [
            ("ROC-AUC (5-fold CV)", f"{benchmark['xgboost_auc']:.3f}", "0.5 is a coin flip, 1.0 is perfect."),
            ("Widest gap in this category", f"{seg_res['gap']:.1f} pts", f"Between the highest and lowest groups in {dimension_name}."),
            ("Customers analyzed", f"{anomaly_res['total_customers']:,}", None)
        ]
    else:
        flagged = active_watchlist(risk_df, decision_threshold * 100)
        kpis = [
            ("Active customers flagged", f"{len(flagged):,}",
             f"Active customers with a churn probability of {decision_threshold:.0%} or more."),
            ("Their annual charges", f"${flagged['MonthlyCharges'].sum() * 12:,.0f}", None),
            ("Of those, in their first year", f"{int((flagged['tenure'] <= 12).sum()):,}", None)
        ]
    for column, (label, value, note) in zip(st.columns(3), kpis):
        column.metric(label, value, help=note, border=True)

    steps_col, report_col = st.columns([3, 2], gap="large")
    with steps_col:
        st.subheader("What to do next")
        steps = "".join(f"<li>{to_safe_html(a)}</li>" for a in actions)
        st.markdown(f'<ol class="wg-steps">{steps}</ol>', unsafe_allow_html=True)
    with report_col:
        st.subheader("Share this view")
        st.write("A one-page report with these findings, evidence and next steps. It opens in any browser.")
        report_html = generate_html_report(
            persona=persona,
            anomaly_info=anomaly_res,
            segment_info=seg_res,
            narrative=narrative,
            confidence=conf_res,
            actions=actions,
            evidence_items=evidence_items,
            auc=auc,
            recall=recall,
            top_feature=top_shap_feature,
            threshold=decision_threshold
        )
        st.download_button(
            "Download report",
            data=report_html.encode("utf-8"),
            file_name=f"whygraph_{persona.lower().replace(' ', '_')}_report.html",
            mime="text/html",
            icon=":material/download:",
            type="primary"
        )


def show_reasons():
    st.subheader("Churn by customer group")
    st.selectbox(
        "Compare customers by",
        [d for d in DIMENSION_LABELS if d in df.columns],
        format_func=DIMENSION_LABELS.get,
        key="segment",
        width=320
    )
    st.plotly_chart(
        segment_bars(
            [segment_label(selected_segment, v) for v in segment_data[selected_segment]],
            segment_data["Churn_Rate"], segment_data["Customers"], anomaly_res["churn_rate"], palette
        ),
        width="stretch", theme=None, config=CHART_CONFIG
    )

    facts = "".join(
        f"<div><dt>{item['category']}</dt><dd>{item['text']}</dd></div>" for item in evidence_items[:4]
    )
    st.markdown(f'<dl class="wg-facts">{facts}</dl>', unsafe_allow_html=True)

    st.subheader("What drives the model's predictions")
    if len(shap_importance_df) > 0:
        top = shap_importance_df.head(10)
        st.plotly_chart(
            driver_bars(
                [clean_feature_name(f) for f in top["Feature"]], top["Mean_Abs_SHAP"], top["Direction"], palette
            ),
            width="stretch", theme=None, config=CHART_CONFIG
        )
        st.caption(
            "Longer bars move predictions more. Color shows what having the feature, or more of it, does to "
            "risk. Computed from SHAP values for 1,000 customers. These are associations, not proven causes."
        )
    else:
        st.info("Install the shap package to see this chart.")

    if persona == "Business Analyst":
        with st.expander("Compare with XGBoost's built-in importance"):
            st.write(
                "This ranks features by how much they improve the model's splits (gain). It has no direction "
                "of its own, so direction here comes from raw churn rates."
            )
            st.dataframe(
                analyze_feature_importance(trained["importance"], df, top_n=8)[["Clean_Feature", "Importance", "Impact"]],
                column_config={
                    "Clean_Feature": "Feature",
                    "Importance": st.column_config.ProgressColumn("Importance", format="%.3f", min_value=0, max_value=float(trained["importance"]["Importance"].max())),
                    "Impact": "Direction"
                },
                hide_index=True, width="stretch"
            )

    st.subheader("How far to trust this")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Evidence score", f"{conf_res['confidence_pct']} / 100", help=(
        "Weighted mix of model skill above chance (60%), recall (20%), the gap between groups (15%) and "
        "sample size (5%). It is a rule of thumb, not a probability."
    ))
    m2.metric("ROC-AUC Score", f"{auc:.3f}", help="Holdout set. 0.5 is a coin flip, 1.0 is perfect.")
    m3.metric("Recall (Sensitivity)", f"{recall:.3f}", help="Share of real churners the model flags at the current threshold.")
    m4.metric("Precision", f"{xgb_metrics['precision']:.3f}", help="Share of flagged customers who really churned.")
    if seg_res["gap"] >= 15:
        separation = "a clear difference, enough to target the top group."
    elif seg_res["gap"] >= 7:
        separation = "a moderate difference. Check other signals before acting broadly."
    else:
        separation = "a small difference. Don't treat this category as a cause on its own."
    st.caption(f"Groups in {dimension_name} differ by {seg_res['gap']:.1f} points: {separation}")


def show_simulator():
    st.subheader("What if more customers signed a one-year contract?")
    controls, results = st.columns([2, 3], gap="large")
    with controls:
        target_conversion = st.slider("Month-to-month customers who switch (%)", 5, 60, 20, 5)
        realized_share = st.slider(
            "How much of the lower churn is due to the contract (%)", 0, 100, 50, 10,
            help=(
                "Customers who choose longer contracts are often more loyal already, so switching "
                "someone's contract rarely delivers the full modeled drop. 50% is a planning "
                "assumption, not a measured value; replace it with an A/B test result."
            )
        )
    sim = simulate_contract_conversion(
        df, scores["oof"], scores["oof_one_year"],
        conversion_rate=target_conversion / 100.0, realized_share=realized_share / 100.0
    )
    with results:
        st.metric("Est. Annual Revenue Kept", f"${sim['annual_revenue_saved']:,.0f}")
        r1, r2 = st.columns(2)
        r1.metric("Customers who switch", f"{sim['converted']:,}")
        r2.metric("Est. Customers Retained", f"{sim['retained']:,.0f}")
    st.caption(
        f"Based on {sim['active_mtm_customers']:,} active month-to-month customers. With everything else held "
        f"fixed, the model scores them {sim['modeled_drop'] * 100:.1f} points lower on a one-year contract, and "
        f"{realized_share}% of that is assumed to be causal. This is a scenario, not a forecast, and it leaves "
        "out the cost of any discount."
    )


def show_model_check():
    st.subheader(f"Results on {xgb_metrics['test_samples']:,} customers the model never saw")
    st.markdown(
        f"""<table class="wg-matrix">
        <tr><th></th><th>Flagged by the model</th><th>Not flagged</th></tr>
        <tr><th>Left</th><td><strong>{xgb_metrics['tp']:,}</strong>caught</td><td><strong>{xgb_metrics['fn']:,}</strong>missed</td></tr>
        <tr><th>Stayed</th><td><strong>{xgb_metrics['fp']:,}</strong>false alarms</td><td><strong>{xgb_metrics['tn']:,}</strong>correctly left alone</td></tr>
        </table>""",
        unsafe_allow_html=True
    )
    st.caption(f"At a {decision_threshold:.0%} decision threshold. Change it in Settings.")

    st.subheader("XGBoost against logistic regression")
    st.write(f"{benchmark['verdict']}. The app uses XGBoost; when they tie, logistic regression is an equally valid, simpler choice.")
    st.dataframe(
        pd.DataFrame({
            "Model": ["XGBoost", "Logistic regression"],
            "ROC-AUC (5-fold CV)": [benchmark["xgboost_auc"], benchmark["logreg_auc"]],
            "Recall": [recall, logreg_metrics["recall"]],
            "Precision": [xgb_metrics["precision"], logreg_metrics["precision"]]
        }),
        column_config={c: st.column_config.NumberColumn(format="%.3f") for c in ("ROC-AUC (5-fold CV)", "Recall", "Precision")},
        hide_index=True, width="stretch"
    )


def show_watchlist():
    st.subheader("Active customers most likely to leave")
    filter_col, search_col = st.columns(2, gap="large")
    min_risk_pct = filter_col.slider(
        "Show customers with a churn probability of at least (%)",
        min_value=10, max_value=90, value=int(round(decision_threshold * 100)), step=5,
        help="Starts at the decision threshold in Settings."
    )
    search_query = search_col.text_input("Find a customer ID", placeholder="e.g. 7590-VHVEG").strip()

    watchlist = active_watchlist(risk_df, min_risk_pct)
    if search_query:
        watchlist = watchlist[watchlist["customerID"].str.contains(search_query, case=False, regex=False)]
    watchlist = watchlist[[
        "customerID", "Churn_Probability", "Recommended_Intervention", "Contract", "tenure", "MonthlyCharges", "PaymentMethod"
    ]]
    if watchlist.empty:
        st.info("No active customers match. Lower the minimum probability or clear the search.")
        return

    st.write(f"**{len(watchlist):,}** customers, highest risk first")
    st.dataframe(
        watchlist,
        column_config={
            "customerID": "Customer",
            "Churn_Probability": st.column_config.ProgressColumn("Churn risk", format="%.0f%%", min_value=0, max_value=100),
            "Recommended_Intervention": st.column_config.TextColumn("Suggested action", width=480),
            "tenure": st.column_config.NumberColumn("Months", help="Months as a customer"),
            "MonthlyCharges": st.column_config.NumberColumn("Monthly charge", format="$%.2f"),
            "PaymentMethod": "Payment method"
        },
        hide_index=True, width="stretch", height=420
    )
    st.download_button(
        "Download this list (CSV)",
        data=watchlist.to_csv(index=False).encode("utf-8"),
        file_name="whygraph_at_risk_customers_action_plan.csv",
        mime="text/csv",
        icon=":material/download:"
    )
    st.caption("Each customer is scored by a model that never saw them in training.")


def show_what_if():
    st.subheader("Describe a customer to see their risk")
    inputs, result = st.columns([1, 1], gap="large")
    options = {c: sorted(df[c].unique()) for c in ("Contract", "InternetService", "PaymentMethod")}

    with inputs:
        a, b = st.columns(2)
        contract = a.selectbox("Contract", options["Contract"])
        internet = b.selectbox("Internet service", options["InternetService"], index=options["InternetService"].index("Fiber optic"))
        tenure = a.slider("Months as a customer", 0, 72, 6)
        monthly = b.slider("Monthly charge ($)", 18, 120, 80)
        payment = a.selectbox("Payment method", options["PaymentMethod"], index=options["PaymentMethod"].index("Electronic check"))
        paperless = b.selectbox("Paperless billing", ["Yes", "No"])
        # Add-ons need an internet plan, so they can't be picked without one.
        no_internet = internet == "No"
        support = a.selectbox("Tech support", ["No", "Yes"], disabled=no_internet)
        security = b.selectbox("Online security", ["No", "Yes"], disabled=no_internet)
        senior = a.selectbox("Senior (65+)", [0, 1], format_func=lambda x: "Yes" if x else "No")

    # Everything the visitor can't set takes the most common value.
    profile = {}
    for col in df.drop(columns=["Churn", "Churn_Flag", "customerID"]).columns:
        profile[col] = df[col].median() if pd.api.types.is_numeric_dtype(df[col]) else df[col].mode().iloc[0]
    profile.update({
        "Contract": contract, "tenure": tenure, "InternetService": internet, "MonthlyCharges": monthly,
        "PaymentMethod": payment, "TechSupport": support, "OnlineSecurity": security,
        "SeniorCitizen": senior, "PaperlessBilling": paperless, "TotalCharges": monthly * max(tenure, 1)
    })
    if no_internet:
        profile.update({col: "No internet service" for col in df.columns if (df[col] == "No internet service").any()})

    explanation = explain_single_customer(
        trained["shap_explainer"], trained["model"],
        encode_customer_row(profile, trained["model_columns"]), top_n=6, raw_profile=profile
    )
    probability = explanation["probability"] * 100
    flagged = explanation["probability"] >= decision_threshold

    with result:
        st.markdown(
            f'<div class="wg-score {"wg-high" if flagged else "wg-low"}">{probability:.0f}%</div>'
            f'<div>chance of leaving. {"Flagged" if flagged else "Not flagged"} at the '
            f'{decision_threshold:.0%} threshold; the overall churn rate is {anomaly_res["churn_rate"]:.0f}%.</div>',
            unsafe_allow_html=True
        )
        if explanation["contributions"]:
            st.markdown("**What pushes this score up or down**")
            st.plotly_chart(
                contribution_bars(
                    [clean_feature_name(c["feature"]) for c in explanation["contributions"]],
                    [c["shap_value"] for c in explanation["contributions"]], palette
                ),
                width="stretch", theme=None, config=CHART_CONFIG
            )
        else:
            st.info("Install the shap package to see what drives this score.")


def show_chat():
    st.subheader("Ask about this analysis")
    if active_api_key:
        st.write("Gemini answers using the figures in this app. It can still be wrong, so check key numbers.")
    else:
        st.info("Add a Gemini API key in Settings (left sidebar) to ask questions. Everything else works without one.")

    history = st.session_state.setdefault("chat_history", [])
    conversation = st.container()

    clicked = None
    for column, text in zip(st.columns(3), ["Why is churn high?", "How much revenue is at risk?", "What should we do first?"]):
        if column.button(text, disabled=not active_api_key, width="stretch"):
            clicked = text
    typed = st.chat_input("Ask about drivers, revenue or next steps", disabled=not active_api_key)
    question = clicked or typed

    if question:
        with st.spinner("Asking Gemini..."):
            answer = answer_question(question, {
                "persona": persona,
                "total_customers": anomaly_res["total_customers"],
                "churn_rate": anomaly_res["churn_rate"],
                "annual_revenue_lost": anomaly_res["annual_revenue_lost"],
                "annual_revenue_at_risk": anomaly_res["annual_revenue_at_risk"],
                "auc": auc,
                "threshold": decision_threshold,
                "recall": recall,
                "benchmark": benchmark,
                "selected_dimension": dimension_name,
                "highest_segment": seg_res["highest_segment"],
                "highest_rate": seg_res["highest_rate"],
                "lowest_segment": seg_res["lowest_segment"],
                "lowest_rate": seg_res["lowest_rate"],
                "top_feature": top_shap_feature,
                "top_shap_features": top_shap_features,
                "anomalous_segments": anomaly_res["anomalous_segments"],
                "evidence_items": evidence_items
            }, model_name=selected_model, api_key=active_api_key)
        if answer.get("error"):
            st.error(f"Gemini couldn't answer: {answer['error']}")
        else:
            history.append({"question": question, "answer": answer["answer"]})

    with conversation:
        for turn in history[-6:]:
            with st.chat_message("user"):
                st.markdown(to_safe_markdown(turn["question"]))
            with st.chat_message("assistant"):
                st.markdown(to_safe_markdown(turn["answer"]))


persona_tab = {
    "Executive": ("Contract simulator", show_simulator),
    "Business Analyst": ("Model check", show_model_check),
    "Customer Success": ("At-risk customers", show_watchlist)
}[persona]
sections = [
    ("Overview", show_overview),
    ("Why customers leave", show_reasons),
    persona_tab,
    ("Test a customer", show_what_if),
    ("Ask", show_chat)
]
for tab, (_, show) in zip(st.tabs([name for name, _ in sections]), sections):
    with tab:
        show()
