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
    threshold: float = 0.5,
    **kwargs
) -> dict:
    """
    Generates dynamic AI narrative insights and summaries tailored per persona.
    Uses Google Gemini API exclusively for reasoning and insight generation.
    """
    highest_seg = segment_info.get("highest_segment", "Month-to-month")
    highest_rate = segment_info.get("highest_rate", 42.7)
    lowest_seg = segment_info.get("lowest_segment", "Two year")
    lowest_rate = segment_info.get("lowest_rate", 2.8)
    churn_rate = anomaly_info.get("churn_rate", 26.5)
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
