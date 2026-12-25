def generate_recommendations(persona: str, segment_info: dict, anomaly_info: dict) -> list:
    """
    Four next steps for the persona, in priority order. The first uses the
    current highest-churn segment and, for executives, the revenue at risk.
    """
    group = "customers " + segment_info.get("highest_phrase", f"in the {segment_info['highest_segment']} group")
    rate = segment_info["highest_rate"]
    at_risk = anomaly_info["annual_revenue_at_risk"]

    if persona == "Executive":
        return [
            f"Put retention budget into {group} first. They churn at {rate:.1f}%.",
            f"Set a target against the ${at_risk:,.0f} of annual revenue at risk among active customers.",
            "Pilot a one-year contract offer with a control group before rolling it out.",
            "Agree who owns follow-up on high-risk customers across Marketing, Customer Success and Pricing."
        ]
    if persona == "Business Analyst":
        return [
            f"Break {group} ({rate:.1f}% churn) down by tenure and internet service.",
            "Compare the SHAP ranking with raw segment churn, and look into any driver where they disagree.",
            "Choose a decision threshold from the cost of a missed churner against the cost of a wasted call.",
            "Design an A/B test for the contract offer, since these patterns are associations, not proven causes."
        ]
    return [
        f"Contact active {group} first. They churn at {rate:.1f}%.",
        "Give every customer in their first 12 months an onboarding check-in.",
        "Offer a tech support or online security trial to internet customers who have neither.",
        "Work through the At-risk customers tab from the top and record the outcome of each call."
    ]
