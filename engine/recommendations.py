def generate_recommendations(persona: str, segment_info: dict, anomaly_info: dict) -> list:
    """
    Generates dynamic, data-driven action recommendations based on persona perspective
    and current empirical segment findings.
    """
    highest_seg = segment_info.get("highest_segment", "Month-to-month")
    highest_rate = segment_info.get("highest_rate", 42.7)
    annual_risk = anomaly_info.get("annual_revenue_at_risk", 0.0)

    if persona == "Executive":
        return [
            f"Prioritize retention funding targeting the high-risk '{highest_seg}' segment (churning at {highest_rate:.1f}%).",
            f"Protect the estimated ${annual_risk:,.0f} in annual revenue at risk among active customers through annual contract incentives.",
            "Establish cross-functional retention SLA between Marketing, Customer Success, and Pricing teams.",
            "Deploy prediction model risk scores to trigger executive intervention for high-value enterprise accounts."
        ]
    elif persona == "Business Analyst":
        return [
            f"Drill down into factor interactions for '{highest_seg}' customers (e.g. Month-to-Month + Fiber Optic + No Support).",
            "Validate XGBoost feature importances against SHAP directional impact values for contract tenure variables.",
            "Audit payment method friction points (e.g. Electronic Check failure rates and involuntary churn).",
            "Conduct A/B testing on contract conversion incentives to quantify elasticity."
        ]
    else:  # Customer Success
        return [
            f"Launch immediate proactive outreach campaign for all '{highest_seg}' accounts in their first 90 days.",
            "Target early-tenure customers (< 12 months) with dedicated onboarding support and regular health checks.",
            "Implement automated alert triggers for customers lacking Tech Support and Security add-ons.",
            "Utilize the At-Risk Customer Watchlist below to assign high-priority cases to CSM accounts."
        ]
