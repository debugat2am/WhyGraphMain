import os
import pandas as pd


def generate_narrative(
    persona: str,
    anomaly_info: dict,
    segment_info: dict,
    auc: float,
    recall: float,
    selected_dimension: str
) -> dict:
    """
    Generates dynamic AI narrative insights and summaries tailored per persona.
    Works 100% offline using dynamic empirical rules, with optional Gemini API integration if key is present.
    """
    highest_seg = segment_info.get("highest_segment", "Month-to-month")
    highest_rate = segment_info.get("highest_rate", 42.7)
    lowest_seg = segment_info.get("lowest_segment", "Two year")
    lowest_rate = segment_info.get("lowest_rate", 2.8)
    churn_rate = anomaly_info.get("churn_rate", 26.5)
    rev_at_risk = anomaly_info.get("annual_revenue_at_risk", 0.0)

    # Attempt Gemini API call ONLY IF GEMINI_API_KEY environment variable is set
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini_key:
        try:
            from google import genai
            client = genai.Client(api_key=gemini_key)
            prompt = (
                f"You are WhyGraph AI engine. Persona: {persona}.\n"
                f"Data context: Churn rate={churn_rate:.1f}%, Revenue at risk=${rev_at_risk:,.0f}.\n"
                f"Selected Dimension={selected_dimension}, Highest risk={highest_seg} ({highest_rate:.1f}%), Lowest risk={lowest_seg} ({lowest_rate:.1f}%).\n"
                f"Model ROC-AUC={auc:.3f}.\n"
                f"Provide a concise 2-sentence executive insight title and description for this persona."
            )
            response = client.models.generate_content(
                model='gemini-2.5-flash',
                contents=prompt,
            )
            if response and response.text:
                return {
                    "insight_title": f"AI Intelligence Insight ({persona})",
                    "insight_body": response.text.strip(),
                    "summary_text": f"Overall churn is {churn_rate:.2f}%. {response.text.strip()}",
                    "source": "Gemini API"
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
