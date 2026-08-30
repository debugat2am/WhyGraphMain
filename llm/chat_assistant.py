import os
import re


def _matches(question: str, keywords) -> bool:
    """Whole-word keyword matching (word-boundary regex) so short tokens
    like 'do' don't accidentally match substrings inside unrelated words
    (e.g. 'random' contains 'do')."""
    return any(re.search(rf"\b{re.escape(k)}\b", question) for k in keywords)


def _build_context_block(context: dict) -> str:
    """Serializes the already-computed WhyGraph metrics into a compact,
    factual block the LLM is instructed to answer strictly from -- this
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


def _offline_answer(question: str, context: dict) -> str:
    """Rule-based fallback: matches question intent to the relevant
    already-computed metric and answers from it directly. Never invents
    a number that isn't in the context dict."""
    q = question.lower()

    # 1. Churn Drivers / Root Causes / Why Churn
    driver_keywords = [
        "driver", "drivers", "cause", "causes", "why", "reason", "reasons",
        "factor", "factors", "trigger", "triggers", "lead", "leads", "leading",
        "drives", "driving"
    ]
    if _matches(q, driver_keywords) or "root cause" in q or "why churn" in q or "churn driver" in q or "churn drivers" in q:
        top_feat = context.get('top_feature', 'N/A')
        sel_dim = context.get('selected_dimension', 'selected')
        hi_seg = context.get('highest_segment', 'N/A')
        hi_rate = context.get('highest_rate', 0)
        lo_seg = context.get('lowest_segment', 'N/A')
        lo_rate = context.get('lowest_rate', 0)

        evidence = context.get("evidence_items", [])
        ev_text = ""
        if evidence:
            items = [e.get('text', '').replace('<b>', '').replace('</b>', '') for e in evidence[:2] if e.get('text')]
            if items:
                ev_text = f" Key evidence includes: {'; '.join(items)}."

        return (
            f"The primary driver of customer churn is <b>{top_feat}</b> (ranked #1 by SHAP contribution). "
            f"Across the <b>{sel_dim}</b> dimension, <b>{hi_seg}</b> customers show the highest risk at "
            f"<b>{hi_rate:.1f}%</b> churn vs <b>{lo_rate:.1f}%</b> for <b>{lo_seg}</b>.{ev_text}"
        )

    # 2. Revenue at Risk / Financial Impact
    revenue_keywords = ["revenue", "money", "arr", "mrr", "cost", "financial", "dollar", "dollars", "loss", "losing"]
    if "$" in q or _matches(q, revenue_keywords) or "revenue at risk" in q:
        rev = context.get('annual_revenue_at_risk', 0)
        return (
            f"Estimated annual revenue at risk from churned accounts is "
            f"<b>${rev:,.0f}</b>, based on the monthly charges of customers who have already churned, annualized."
        )

    # 3. Recommended Actions / What Should We Do First
    action_keywords = ["action", "actions", "recommend", "recommends", "recommendation", "recommendations", "should", "next", "mitigate", "first"]
    if _matches(q, action_keywords) or "what should we do" in q or "what to do" in q or "next step" in q or "next steps" in q:
        hi_seg = context.get('highest_segment', 'N/A')
        hi_rate = context.get('highest_rate', 0)
        lo_rate = context.get('lowest_rate', 0)
        return (
            f"Start with the <b>{hi_seg}</b> segment -- it has the largest gap "
            f"from the lowest-risk group ({hi_rate:.1f}% vs {lo_rate:.1f}%). "
            f"See the Recommended Actions panel below for persona-specific next steps."
        )

    # 4. Churn Rate / Overall Churn
    rate_keywords = ["rate", "percentage", "percent"]
    if "churn rate" in q or "overall churn" in q or "how much churn" in q or ("churn" in q and _matches(q, rate_keywords)):
        rate = context.get('churn_rate', 0)
        return f"Overall churn rate is currently <b>{rate:.2f}%</b>."

    # 5. Model Feature Importance / SHAP Predictors
    feature_keywords = ["feature", "features", "important", "importance", "predict", "predictor", "predictors", "shap"]
    if _matches(q, feature_keywords):
        top_feat = context.get('top_feature', 'N/A')
        return (
            f"The single most influential feature on the model's churn prediction, ranked by mean absolute "
            f"SHAP contribution, is <b>{top_feat}</b>."
        )

    # 6. Confidence / Model Accuracy
    confidence_keywords = ["confidence", "confident", "reliable", "reliability", "trust", "sure", "accuracy", "auc", "recall"]
    if _matches(q, confidence_keywords):
        auc = context.get('auc', 0)
        rec = context.get('recall', 0)
        return (
            f"The model's ROC-AUC is {auc:.3f} and recall is {rec:.3f}. "
            f"Combined with the segment separation observed, WhyGraph's confidence engine treats this as a "
            f"reasonably well-supported signal, not a certainty -- always check the Ambiguity panel before "
            f"acting on a single dimension."
        )

    # 7. Total Customer Count / Dataset Size (Explicit count questions ONLY)
    if "how many" in q or "total customers" in q or "customer count" in q or "number of customers" in q or "dataset size" in q:
        total = context.get('total_customers', 'N/A')
        return f"There are {total} customers in the current dataset."

    # Generic grounded fallback -- summarizes what we actually know
    return (
        f"Here's what the current data shows: overall churn is {context.get('churn_rate', 0):.2f}%, "
        f"the highest-risk <b>{context.get('selected_dimension', 'segment')}</b> group is "
        f"<b>{context.get('highest_segment', 'N/A')}</b> at {context.get('highest_rate', 0):.1f}% churn, and the "
        f"model's top driver is <b>{context.get('top_feature', 'N/A')}</b>. Ask me about revenue at risk, "
        f"root causes, confidence, or recommended actions for more detail."
    )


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
    Uses Gemini API for fluent, intelligent phrasing if an API key is available;
    otherwise uses a deterministic offline rule engine over the same
    context, so the assistant works fully offline.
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
    context_block = _build_context_block(context)

    if gemini_key:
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
        except Exception:
            pass  # fall back silently to the offline engine

    return {
        "answer": _offline_answer(question, context),
        "source": "Offline Reasoning Engine"
    }
