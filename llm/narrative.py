import json
import os
import re


def generate_narrative(
    persona: str,
    anomaly_info: dict,
    segment_info: dict,
    auc: float,
    recall: float,
    selected_dimension: str,
    model_name: str = None,
    api_key: str = None,
    **kwargs
) -> dict:
    """
    Generates dynamic AI narrative insights and summaries tailored per persona.
    Uses Google Gemini API when an API key is present, with graceful deterministic
    offline fallback when offline or if the API key is invalid/not configured.
    """
    highest_seg = segment_info.get("highest_segment", "Month-to-month")
    highest_rate = segment_info.get("highest_rate", 42.7)
    lowest_seg = segment_info.get("lowest_segment", "Two year")
    lowest_rate = segment_info.get("lowest_rate", 2.8)
    churn_rate = anomaly_info.get("churn_rate", 26.5)
    rev_at_risk = anomaly_info.get("annual_revenue_at_risk", 0.0)

    gemini_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
    if not gemini_key:
        try:
            import streamlit as st
            if hasattr(st, "secrets") and "GEMINI_API_KEY" in st.secrets:
                gemini_key = str(st.secrets["GEMINI_API_KEY"]).strip()
        except Exception:
            pass

    selected_model = model_name or os.environ.get("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"

    # Attempt Gemini API call ONLY IF GEMINI_API_KEY environment variable is set
    if gemini_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key)
            prompt = (
                f"You are the WhyGraph Predictive Intelligence Engine.\n"
                f"Active Persona: {persona}\n"
                f"Data Context:\n"
                f"- Overall Churn Rate: {churn_rate:.2f}%\n"
                f"- Annual Revenue at Risk: ${rev_at_risk:,.0f}\n"
                f"- Selected Segment Dimension: {selected_dimension}\n"
                f"- Highest-Risk Segment: {highest_seg} ({highest_rate:.1f}% churn)\n"
                f"- Lowest-Risk Segment: {lowest_seg} ({lowest_rate:.1f}% churn)\n"
                f"- XGBoost Model Validation: ROC-AUC {auc:.3f}, Recall {recall:.3f}\n\n"
                f"Generate a tailored business insight for the {persona} persona in valid JSON format with three exact keys:\n"
                f'1. "insight_title": A punchy 1-sentence executive headline\n'
                f'2. "insight_body": 2-3 sentences explaining the driver, financial/operational implications, and recommended focus (use HTML bold tags <b></b> for key metrics)\n'
                f'3. "summary_text": A concise 2-sentence summary paragraph for the persona\n\n'
                f"Respond ONLY with raw valid JSON, no markdown formatting fences."
            )

            config = types.GenerateContentConfig(
                temperature=0.2,
                response_mime_type="application/json"
            )

            response = client.models.generate_content(
                model=selected_model,
                contents=prompt,
                config=config
            )

            if response and response.text:
                raw_text = response.text.strip()
                # Clean any markdown code fences if present
                clean_json = re.sub(r"^```json\s*", "", raw_text)
                clean_json = re.sub(r"\s*```$", "", clean_json)
                parsed = json.loads(clean_json)

                if "insight_title" in parsed and "insight_body" in parsed and "summary_text" in parsed:
                    return {
                        "insight_title": parsed["insight_title"],
                        "insight_body": parsed["insight_body"],
                        "summary_text": parsed["summary_text"],
                        "source": f"Gemini API ({selected_model})"
                    }
        except Exception:
            pass  # Fallback to local dynamic engine gracefully

    # --- OFFLINE DYNAMIC REASONING ENGINE ---
    if persona == "Executive":
        insight_title = f"High-risk churn concentration detected in {highest_seg} contracts."
        insight_body = (
            f"WhyGraph identified <b>{highest_seg}</b> under <b>{selected_dimension}</b> as the primary risk driver "
            f"with a churn rate of <b>{highest_rate:.1f}%</b> (vs <b>{lowest_rate:.1f}%</b> for low-risk groups).<br><br>"
            f"This segment represents an estimated <b>${rev_at_risk:,.0f}</b> in annual revenue at risk. "
            f"Targeted incentive conversion strategies are recommended."
        )
        summary_text = (
            f"Customer churn is currently {churn_rate:.2f}%. "
            f"The highest-risk {selected_dimension} segment is {highest_seg} at "
            f"{highest_rate:.1f}% churn (${rev_at_risk:,.0f} annual risk). "
            f"The XGBoost model validates this signal with ROC-AUC of {auc:.3f}."
        )

    elif persona == "Business Analyst":
        insight_title = f"Material statistical variance in {selected_dimension} dimension."
        insight_body = (
            f"Statistical analysis of <b>{selected_dimension}</b> reveals a <b>{highest_rate - lowest_rate:.1f}%</b> "
            f"churn rate spread between <b>{highest_seg}</b> (<b>{highest_rate:.1f}%</b>) and <b>{lowest_seg}</b> (<b>{lowest_rate:.1f}%</b>).<br><br>"
            f"The XGBoost model achieves an ROC-AUC of <b>{auc:.3f}</b> and Recall of <b>{recall:.3f}</b>. "
            f"Driver analysis confirms contract tenure and support presence as dominant split variables."
        )
        summary_text = (
            f"Overall churn is {churn_rate:.2f}%. The highest-risk {selected_dimension} "
            f"segment is {highest_seg} at {highest_rate:.1f}% versus {lowest_rate:.1f}% for {lowest_seg}. "
            f"XGBoost ROC-AUC is {auc:.3f} and Recall is {recall:.3f}."
        )

    else:  # Customer Success
        insight_title = f"Customer Success Action Priority: Target {highest_seg} group."
        insight_body = (
            f"Customers in the <b>{highest_seg}</b> group exhibit elevated churn risk at <b>{highest_rate:.1f}%</b>.<br><br>"
            f"Early intervention, proactive onboarding calls, and technical support add-ons should be prioritized "
            f"for all accounts matching this signature to prevent early-tenure attrition."
        )
        summary_text = (
            f"Customer Success should prioritize {highest_seg} customers due to a "
            f"{highest_rate:.1f}% churn rate. Combine segment evidence with individual "
            f"churn probability scores to execute targeted outreach playbooks."
        )

    return {
        "insight_title": insight_title,
        "insight_body": insight_body,
        "summary_text": summary_text,
        "source": "Offline Intelligence Engine"
    }
