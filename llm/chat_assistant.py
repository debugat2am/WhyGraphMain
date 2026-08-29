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
        f"Total customers: {context.get('total_customers', 'N/A')}",
        f"Overall churn rate: {context.get('churn_rate', 0):.2f}%",
        f"Annual revenue at risk: ${context.get('annual_revenue_at_risk', 0):,.0f}",
        f"Model ROC-AUC: {context.get('auc', 0):.3f}",
        f"Model recall: {context.get('recall', 0):.3f}",
        f"Currently selected segment dimension: {context.get('selected_dimension', 'N/A')}",
        f"Highest-risk group in that dimension: {context.get('highest_segment', 'N/A')} "
        f"at {context.get('highest_rate', 0):.1f}% churn",
        f"Lowest-risk group in that dimension: {context.get('lowest_segment', 'N/A')} "
        f"at {context.get('lowest_rate', 0):.1f}% churn",
        f"Top predictive feature (SHAP): {context.get('top_feature', 'N/A')}",
    ]
    for ev in context.get("evidence_items", [])[:4]:
        lines.append(f"Evidence — {ev.get('category', '')}: {ev.get('text', '').replace('<b>', '').replace('</b>', '')}")
    return "\n".join(lines)


def _offline_answer(question: str, context: dict) -> str:
    """Rule-based fallback: matches question intent to the relevant
    already-computed metric and answers from it directly. Never invents
    a number that isn't in the context dict."""
    q = question.lower()

    if "$" in q or _matches(q, ["revenue", "money", "arr", "mrr", "cost"]):
        return (
            f"Estimated annual revenue at risk from churned accounts is "
            f"${context.get('annual_revenue_at_risk', 0):,.0f}, based on the monthly charges "
            f"of customers who have already churned, annualized."
        )

    if _matches(q, ["why", "cause", "driver", "reason"]) or "root cause" in q:
        return (
            f"The strongest evidence points to the <b>{context.get('selected_dimension', 'selected')}</b> dimension: "
            f"<b>{context.get('highest_segment', 'N/A')}</b> customers churn at "
            f"<b>{context.get('highest_rate', 0):.1f}%</b> vs <b>{context.get('lowest_rate', 0):.1f}%</b> for "
            f"<b>{context.get('lowest_segment', 'N/A')}</b>. The model's top SHAP-ranked driver overall is "
            f"<b>{context.get('top_feature', 'N/A')}</b>."
        )

    if _matches(q, ["confidence", "confident", "reliable", "trust", "sure"]):
        return (
            f"The model's ROC-AUC is {context.get('auc', 0):.3f} and recall is {context.get('recall', 0):.3f}. "
            f"Combined with the segment separation observed, WhyGraph's confidence engine treats this as a "
            f"reasonably well-supported signal, not a certainty -- always check the Ambiguity panel before "
            f"acting on a single dimension."
        )

    if "how many" in q or _matches(q, ["customers", "customer", "total", "count"]):
        return f"There are {context.get('total_customers', 'N/A')} customers in the current dataset."

    if "churn rate" in q or "overall churn" in q or "how much churn" in q:
        return f"Overall churn rate is currently {context.get('churn_rate', 0):.2f}%."

    if _matches(q, ["feature", "features", "important", "predict", "predictor"]):
        return (
            f"The single most influential feature on the model's churn prediction, ranked by mean absolute "
            f"SHAP contribution, is <b>{context.get('top_feature', 'N/A')}</b>."
        )

    if _matches(q, ["action", "actions", "recommend", "should", "next"]):
        return (
            f"Start with the <b>{context.get('highest_segment', 'N/A')}</b> segment -- it has the largest gap "
            f"from the lowest-risk group ({context.get('highest_rate', 0):.1f}% vs {context.get('lowest_rate', 0):.1f}%). "
            f"See the Recommended Actions panel below for persona-specific next steps."
        )

    # Generic grounded fallback -- summarizes what we actually know
    return (
        f"Here's what the current data shows: overall churn is {context.get('churn_rate', 0):.2f}%, "
        f"the highest-risk <b>{context.get('selected_dimension', 'segment')}</b> group is "
        f"<b>{context.get('highest_segment', 'N/A')}</b> at {context.get('highest_rate', 0):.1f}% churn, and the "
        f"model's top driver is <b>{context.get('top_feature', 'N/A')}</b>. Ask me about revenue at risk, "
        f"root causes, confidence, or recommended actions for more detail."
    )


def answer_question(question: str, context: dict) -> dict:
    """
    Answers a natural-language question about the dashboard, grounded in
    the already-computed WhyGraph metrics (never re-invents numbers).
    Tries Gemini for a more fluent answer if GEMINI_API_KEY is set;
    otherwise uses a deterministic offline rule engine over the same
    context, so the assistant works fully offline for the demo.
    """
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    context_block = _build_context_block(context)

    if gemini_key:
        try:
            from google import genai
            client = genai.Client(api_key=gemini_key)
            prompt = (
                "You are the WhyGraph AI assistant embedded in a churn-analytics dashboard. "
                "Answer the user's question in 2-4 sentences, using ONLY the facts below. "
                "Never invent a number that isn't listed. If the question can't be answered "
                "from these facts, say so and suggest what to check instead.\n\n"
                f"FACTS:\n{context_block}\n\n"
                f"QUESTION: {question}"
            )
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            if response and response.text:
                return {"answer": response.text.strip(), "source": "Gemini API"}
        except Exception:
            pass  # fall back silently to the offline engine

    return {"answer": _offline_answer(question, context), "source": "Offline Reasoning Engine"}
