import json
import os
import re


def rule_based_narrative(
    persona: str,
    anomaly_info: dict,
    segment_info: dict,
    recall: float,
    selected_dimension: str,
    threshold: float = 0.5
) -> dict:
    """Builds the narrative from templates and computed metrics, without any AI call."""
    high = segment_info.get("highest_phrase", f"in the {segment_info['highest_segment']} group")
    low = segment_info.get("lowest_phrase", f"in the {segment_info['lowest_segment']} group")
    high_rate, low_rate = segment_info["highest_rate"], segment_info["lowest_rate"]
    churn_rate = anomaly_info["churn_rate"]
    at_risk = anomaly_info["annual_revenue_at_risk"]
    lost = anomaly_info["annual_revenue_lost"]

    title = f"Customers {high} churn at {high_rate:.1f}%, against {low_rate:.1f}% for those {low}"
    caveat = "This is a pattern in the data, not proof of cause."

    if persona == "Business Analyst":
        body = (
            f"The gap across {selected_dimension.lower()} is <b>{segment_info['gap']:.1f} points</b>, with overall churn at "
            f"<b>{churn_rate:.1f}%</b>. At a {threshold:.0%} threshold the model catches <b>{recall:.0%}</b> of "
            f"churners in the holdout set. {caveat}"
        )
        summary = (
            f"The {selected_dimension.lower()} groups differ by {segment_info['gap']:.1f} points in churn rate. "
            f"The model's holdout recall is {recall:.0%} at a {threshold:.0%} threshold."
        )
    elif persona == "Customer Success":
        body = (
            f"Overall churn is <b>{churn_rate:.1f}%</b>, so start outreach here. The At-risk customers tab ranks "
            f"every active customer by predicted risk and suggests an action for each. {caveat}"
        )
        summary = (
            f"Start with active customers {high}, who churn at {high_rate:.1f}% against {churn_rate:.1f}% overall."
        )
    else:
        body = (
            f"Churn has already cost <b>${lost:,.0f}</b> in annual revenue, and a further <b>${at_risk:,.0f}</b> "
            f"is at risk among active customers. {caveat}"
        )
        summary = (
            f"Churn stands at {churn_rate:.1f}%, with ${at_risk:,.0f} in annual revenue at risk among active "
            f"customers. Customers {high} are the clearest place to focus retention."
        )

    return {
        "insight_title": title,
        "insight_body": body,
        "summary_text": summary,
        "source": "WhyGraph rules (no AI)"
    }


def generate_narrative(
    persona: str,
    anomaly_info: dict,
    segment_info: dict,
    auc: float,
    recall: float,
    selected_dimension: str,
    model_name: str = None,
    api_key: str = None,
    threshold: float = 0.5,
    **kwargs
) -> dict:
    """
    Generates dynamic AI narrative insights and summaries tailored per persona.
    Uses Google Gemini API exclusively for reasoning and insight generation.
    """
    highest_seg = segment_info["highest_segment"]
    highest_rate = segment_info["highest_rate"]
    lowest_seg = segment_info["lowest_segment"]
    lowest_rate = segment_info["lowest_rate"]
    churn_rate = anomaly_info["churn_rate"]
    rev_at_risk = anomaly_info.get("annual_revenue_at_risk", 0.0)
    rev_lost = anomaly_info.get("annual_revenue_lost", 0.0)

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
            "insight_title": "Gemini API Key Required",
            "insight_body": "Please enter a valid Google Gemini API key in the sidebar to generate AI narrative insights.",
            "summary_text": "Please enter a valid Google Gemini API key in the sidebar to generate the persona summary.",
            "source": "Gemini API (Not Configured)",
            "error": "No Gemini API key provided."
        }

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=gemini_key)
        prompt = (
            f"You are the WhyGraph Predictive Intelligence Engine.\n"
            f"Active Persona: {persona}\n"
            f"Data Context:\n"
            f"- Overall Churn Rate: {churn_rate:.2f}%\n"
            f"- Annual Revenue Lost (customers who already churned): ${rev_lost:,.0f}\n"
            f"- Annual Revenue at Risk (active customers' charges x churn probability): ${rev_at_risk:,.0f}\n"
            f"- Selected Segment Dimension: {selected_dimension}\n"
            f"- Highest-Risk Segment: {highest_seg} ({highest_rate:.1f}% churn)\n"
            f"- Lowest-Risk Segment: {lowest_seg} ({lowest_rate:.1f}% churn)\n"
            f"- XGBoost Model Validation: ROC-AUC {auc:.3f}, Recall {recall:.3f} at a {threshold:.0%} decision threshold\n\n"
            f"Generate a tailored business insight for the {persona} persona in valid JSON format with three exact keys:\n"
            f'1. "insight_title": A punchy 1-sentence executive headline\n'
            f'2. "insight_body": 2-3 sentences explaining the driver, financial/operational implications, and recommended focus (plain text, no HTML; use **bold** for key metrics)\n'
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
            else:
                return {
                    "insight_title": "Unexpected AI Response Format",
                    "insight_body": "Gemini API returned an incomplete response structure. Please try again.",
                    "summary_text": "Gemini API returned an incomplete response structure.",
                    "source": f"Gemini API ({selected_model})",
                    "error": "Incomplete response structure from Gemini API."
                }
        else:
            return {
                "insight_title": "Empty AI Response",
                "insight_body": "Received an empty response from Gemini API. Please try again.",
                "summary_text": "Received an empty response from Gemini API.",
                "source": f"Gemini API ({selected_model})",
                "error": "Empty response from Gemini API."
            }

    except Exception as e:
        return {
            "insight_title": "Gemini Narrative Generation Failed",
            "insight_body": f"Failed to generate AI narrative via Gemini API: {str(e)}. Please verify your API key and model selection.",
            "summary_text": f"Failed to generate persona summary: {str(e)}.",
            "source": "Gemini API (Error)",
            "error": str(e)
        }
