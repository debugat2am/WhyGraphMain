import os
import re


def _clean_str(val) -> str:
    """Helper to clean HTML tags or raw dict representations into human-readable text."""
    if val is None:
        return ""
    if isinstance(val, dict):
        val = val.get("text") or val.get("segment") or val.get("name") or str(val)
    s = str(val)
    # Strip HTML tags like <b>, </b>, <i>, </i>, <br>, etc.
    s = re.sub(r"<[^>]+>", "", s)
    return s.strip()


def _clean_feature_name(feat) -> str:
    """Maps feature column names and one-hot encoded strings to clean English business terms."""
    if not feat:
        return "N/A"
    s = str(feat).strip()

    name_map = {
        "Contract_Month-to-month": "Month-to-Month Contract",
        "Contract_One year": "One-Year Contract",
        "Contract_Two year": "Two-Year Contract",
        "Contract: Month-to-month": "Month-to-Month Contract",
        "Contract: One year": "One-Year Contract",
        "Contract: Two year": "Two-Year Contract",
        "InternetService_Fiber optic": "Fiber Optic Internet",
        "InternetService_DSL": "DSL Internet",
        "InternetService_No": "No Internet Service",
        "PaymentMethod_Electronic check": "Electronic Check Payment",
        "PaymentMethod_Mailed check": "Mailed Check Payment",
        "PaymentMethod_Bank transfer (automatic)": "Bank Transfer Payment",
        "PaymentMethod_Credit card (automatic)": "Credit Card Payment",
        "TechSupport_No": "No Tech Support",
        "TechSupport_Yes": "Tech Support Enabled",
        "TechSupport_No internet service": "No Tech Support (No Internet)",
        "OnlineSecurity_No": "No Online Security",
        "OnlineSecurity_Yes": "Online Security Enabled",
        "OnlineSecurity_No internet service": "No Online Security (No Internet)",
        "tenure": "Tenure",
        "Tenure(Months)": "Tenure (Months)",
        "Tenure (Months)": "Tenure (Months)",
        "MonthlyCharges": "Monthly Charges",
        "Monthly Charges ($)": "Monthly Charges ($)",
        "TotalCharges": "Total Charges",
        "Total Charges ($)": "Total Charges ($)",
        "SeniorCitizen": "Senior Citizen Status",
        "PaperlessBilling": "Paperless Billing",
        "Churn_Flag": "Churn Status"
    }

    if s in name_map:
        return name_map[s]

    # Clean unmapped underscores or snake_case
    cleaned = s.replace("_", " ").replace("  ", " ").strip()
    return cleaned


def _build_context_block(context: dict) -> str:
    """Serializes the already-computed WhyGraph metrics into clean, plain-English labeled
    facts so Gemini receives structured human-readable text instead of raw code variables."""
    lines = []

    # Persona / View
    persona = context.get("persona", "Executive")
    lines.append(f"Target Audience Perspective: {persona}")

    # Core Business KPIs
    total_cust = context.get("total_customers")
    if total_cust is not None:
        if isinstance(total_cust, (int, float)):
            lines.append(f"Total Customer Base: {total_cust:,.0f} customers")
        else:
            lines.append(f"Total Customer Base: {total_cust}")

    churn_rate = context.get("churn_rate")
    if churn_rate is not None:
        lines.append(f"Overall Customer Churn Rate: {churn_rate:.2f}%")

    rev_risk = context.get("annual_revenue_at_risk")
    if rev_risk is not None:
        if isinstance(rev_risk, (int, float)):
            lines.append(f"Annual Revenue at Risk (active customers' charges x churn probability): ${rev_risk:,.0f}")
        else:
            lines.append(f"Annual Revenue at Risk: {rev_risk}")

    rev_lost = context.get("annual_revenue_lost")
    if rev_lost is not None:
        lines.append(f"Annual Revenue Lost (customers who already churned): ${rev_lost:,.0f}")

    auc = context.get("auc")
    recall = context.get("recall")
    if auc is not None and recall is not None:
        lines.append(f"Model Predictive Accuracy: ROC-AUC {auc:.3f}, Recall {recall * 100:.1f}% at a {context.get('threshold', 0.5):.0%} decision threshold")
    elif auc is not None:
        lines.append(f"Model Predictive Accuracy: ROC-AUC {auc:.3f}")

    # Benchmark comparison
    bench = context.get("benchmark")
    if isinstance(bench, dict) and bench:
        xgb_auc = bench.get("xgboost_auc", 0)
        log_auc = bench.get("logreg_auc", 0)
        lines.append(f"Model Benchmark: XGBoost ROC-AUC {xgb_auc:.3f} vs Logistic Regression Baseline {log_auc:.3f}")
        if bench.get("verdict"):
            lines.append(f"Benchmark Verdict: {bench['verdict']}")

    # Dimension & Risk Segments
    dimension = context.get("selected_dimension", "Contract")
    highest_seg = context.get("highest_segment", "N/A")
    highest_rate = context.get("highest_rate", 0)
    lowest_seg = context.get("lowest_segment", "N/A")
    lowest_rate = context.get("lowest_rate", 0)

    lines.append(f"Currently Analyzed Dimension: {dimension}")
    lines.append(f"Highest-Risk Segment in {dimension}: {highest_seg} ({highest_rate:.1f}% churn rate)")
    lines.append(f"Lowest-Risk Segment in {dimension}: {lowest_seg} ({lowest_rate:.1f}% churn rate)")

    # SHAP Predictive Factors
    top_feat = _clean_feature_name(context.get("top_feature", "N/A"))
    lines.append(f"Top Predictive Churn Driver (SHAP): {top_feat}")

    shap_features = context.get("top_shap_features", [])
    if isinstance(shap_features, list) and shap_features:
        clean_shap = [_clean_feature_name(f) for f in shap_features[:5] if f]
        if clean_shap:
            lines.append(f"Top 5 Influential Risk Drivers (SHAP Importance): {', '.join(clean_shap)}")

    # Key Anomalies
    anomalies = context.get("anomalous_segments", [])
    if isinstance(anomalies, list) and anomalies:
        anom_strs = []
        for a in anomalies[:3]:
            if isinstance(a, dict):
                dim = a.get("dimension", "")
                seg = a.get("segment", "")
                rate = a.get("churn_rate", 0)
                if dim and seg:
                    anom_strs.append(f"{dim} - {seg}: {rate:.1f}% churn")
        if anom_strs:
            lines.append(f"High-Risk Segment Anomalies Detected: {'; '.join(anom_strs)}")

    # Evidence Insights
    evidence = context.get("evidence_items", [])
    if isinstance(evidence, list) and evidence:
        for ev in evidence[:4]:
            if isinstance(ev, dict):
                cat = ev.get("category", "Evidence")
                text = _clean_str(ev.get("text", ""))
                if text:
                    lines.append(f"Key Finding ({cat}): {text}")

    return "\n".join(lines)


def _sanitize_response(text: str) -> str:
    """Sanitizes Gemini response text to guarantee no raw variable leaks while preserving valid Markdown formatting and exact numbers."""
    if not text:
        return ""

    # Replace any potential raw code leak phrases
    leak_patterns = [
        (r"\bannualrevenueatriskacross\b", "annual revenue at risk across"),
        (r"\bannualrevenueatrisk\b", "annual revenue at risk"),
        (r"\btotalcustomers\b", "total customers"),
        (r"\bPredictiveSHAPAnalysis\b", "predictive SHAP analysis"),
        (r"\bchurnrate\b", "churn rate"),
        (r"\bhighestsegment\b", "highest risk segment"),
        (r"\blowestsegment\b", "lowest risk segment"),
        (r"\bselecteddimension\b", "selected dimension"),
        (r"\btopfeature\b", "top predictive feature"),
        (r"\bChurn_Flag\b", "churn status"),
    ]
    for pattern, replacement in leak_patterns:
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Clean empty/broken markdown artifacts like **** or ** ** without disturbing valid bold Markdown
    text = re.sub(r"\*\*\s*\*\*", "", text)
    
    # Normalize multiple blank lines to double-newlines while preserving single newlines
    text = re.sub(r"\n\s*\n\s*\n+", "\n\n", text).strip()
    return text


def answer_question(
    question: str,
    context: dict,
    model_name: str = None,
    api_key: str = None,
    **kwargs
) -> dict:
    """
    Answers a natural-language question about the dashboard, grounded in
    the already-computed WhyGraph metrics. The prompt tells Gemini to use only
    those numbers, which reduces but can't rule out mistakes.
    Uses Google Gemini API exclusively for reasoning and response generation.
    """
    gemini_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not gemini_key:
        try:
            import streamlit as st
            if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
                gemini_key = str(st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:
            pass

    selected_model = model_name or os.environ.get("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"

    if not gemini_key:
        return {
            "answer": "⚠️ **Gemini API Key Required**: Please enter a valid Google Gemini API key in the sidebar to use the Ask WhyGraph assistant.",
            "source": "Gemini API (Not Configured)",
            "error": "No Gemini API key provided."
        }

    context_block = _build_context_block(context)

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=gemini_key)
        system_instruction = (
            "You are WhyGraph AI, an expert executive decision-support assistant embedded in a customer churn analytics dashboard.\n"
            "Your objective is to provide clear, professional, natural-language business analysis (2-4 sentences) grounded STRICTLY in the supplied computed metrics.\n\n"
            "CRITICAL RULES FOR RESPONSE FORMATTING:\n"
            "1. GROUNDING & CONSISTENT METRICS: Answer ONLY using the facts listed below. Preserve all exact figures, currency values, and percentages exactly as given in the facts. Annual revenue lost (already churned) and annual revenue at risk (active customers) are different figures: never swap, add or confuse them, and never introduce external numbers.\n"
            "2. NO CODE LEAKS: NEVER reproduce internal code names, raw Python variable names, or concatenated field names "
            "(e.g., NEVER write 'annualrevenueatriskacross', 'totalcustomers', 'PredictiveSHAPAnalysis', 'Tenure(Months)', 'Churn_Flag', or similar code syntax).\n"
            "3. CLEAN MARKDOWN FORMATTING: Use clean, standard Markdown bolding on key business terms, segment names, and numeric values (e.g., **Month-to-Month Contract**). Do NOT output raw JSON, Python dictionaries, serialization artifacts, or broken code blocks.\n"
            "4. NATURAL EXECUTIVE STYLE: Write in smooth, executive-ready English paragraphs. Explain risk, drivers, financial impact, or recommended steps clearly."
        )
        prompt = (
            f"FACTS FROM COMPUTED DASHBOARD ANALYSIS:\n"
            f"{context_block}\n\n"
            f"USER QUESTION: {question}\n\n"
            f"Provide a concise, natural-language executive answer grounded strictly in the facts above."
        )

        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
        )

        response = client.models.generate_content(
            model=selected_model,
            contents=prompt,
            config=config
        )

        if response and response.text:
            clean_ans = _sanitize_response(response.text.strip())
            return {
                "answer": clean_ans,
                "source": f"Gemini API ({selected_model})"
            }
        else:
            return {
                "answer": "❌ **Gemini Error**: Received an empty response from the Gemini API. Please try asking your question again.",
                "source": f"Gemini API ({selected_model})",
                "error": "Empty response from Gemini API."
            }
    except Exception as e:
        return {
            "answer": f"❌ **Gemini Request Failed**: {str(e)}. Please check your Gemini API key and model selection.",
            "source": "Gemini API (Error)",
            "error": str(e)
        }
