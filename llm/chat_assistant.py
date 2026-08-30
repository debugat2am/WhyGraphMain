import os


def _build_context_block(context: dict) -> str:
    """Serializes the already-computed WhyGraph metrics into a compact,
    factual block the Gemini model is instructed to answer strictly from -- this
    is what keeps the assistant grounded instead of hallucinating numbers."""
    lines = [
        f"Persona perspective: {context.get('persona', 'Executive')}",
        f"Total customers: {context.get('total_customers', 'N/A')}",
        f"Overall churn rate: {context.get('churn_rate', 0):.2f}%",
        f"Annual revenue at risk: ${context.get('annual_revenue_at_risk', 0):,.0f}",
        f"Model ROC-AUC: {context.get('auc', 0):.3f}",
        f"Model recall: {context.get('recall', 0):.3f}",
    ]

    # Benchmark comparison against baseline
    if "benchmark" in context and isinstance(context["benchmark"], dict):
        bench = context["benchmark"]
        lines.append(
            f"Model benchmark: XGBoost ROC-AUC {bench.get('xgboost_auc', 0):.3f} vs "
            f"Logistic Regression baseline {bench.get('logreg_auc', 0):.3f}"
        )

    # Segment dimension information
    lines.extend([
        f"Currently selected segment dimension: {context.get('selected_dimension', 'N/A')}",
        f"Highest-risk group in that dimension: {context.get('highest_segment', 'N/A')} "
        f"at {context.get('highest_rate', 0):.1f}% churn",
        f"Lowest-risk group in that dimension: {context.get('lowest_segment', 'N/A')} "
        f"at {context.get('lowest_rate', 0):.1f}% churn",
        f"Top predictive feature (SHAP): {context.get('top_feature', 'N/A')}",
    ])

    # Top SHAP features list
    shap_features = context.get("top_shap_features", [])
    if shap_features:
        lines.append(f"Top influential SHAP features: {', '.join(str(f) for f in shap_features[:5])}")

    # Anomalous segments
    anomalies = context.get("anomalous_segments", [])
    if anomalies:
        anom_strs = [
            f"{a.get('dimension')}: {a.get('segment')} ({a.get('churn_rate', 0):.1f}% churn)"
            for a in anomalies[:3]
        ]
        lines.append(f"Key anomalous high-risk segments: {'; '.join(anom_strs)}")

    # Evidence items
    for ev in context.get("evidence_items", [])[:4]:
        lines.append(f"Evidence — {ev.get('category', '')}: {ev.get('text', '').replace('<b>', '').replace('</b>', '')}")

    return "\n".join(lines)


def answer_question(
    question: str,
    context: dict,
    model_name: str = None,
    api_key: str = None,
    **kwargs
) -> dict:
    """
    Answers a natural-language question about the dashboard, grounded in
    the already-computed WhyGraph metrics (never re-invents numbers).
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
            "You are WhyGraph AI, an expert predictive intelligence assistant embedded in a churn analytics dashboard. "
            "Your objective is to give clear, concise, executive-ready answers (2-4 sentences) strictly based on the provided dashboard facts. "
            "CRITICAL RULES:\n"
            "1. Answer ONLY using the facts listed below. Never invent, estimate, or extrapolate numbers not present in the facts.\n"
            "2. Bold key metrics, segment names, and financial figures (e.g. **42.7%**, **Month-to-month**, **$2,860,000**).\n"
            "3. If a question cannot be answered from the provided facts, state clearly what data is available and suggest exploring that dimension.\n"
            "4. Maintain a professional, data-grounded tone."
        )
        prompt = (
            f"FACTS FROM CURRENT DASHBOARD ANALYSIS:\n"
            f"{context_block}\n\n"
            f"USER QUESTION: {question}"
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
            return {
                "answer": response.text.strip(),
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
