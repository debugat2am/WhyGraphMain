def get_persona_config(persona_name: str) -> dict:
    """
    Returns persona configurations defining UI layout priorities, focus statements,
    target metrics, and component visibility.
    """
    configs = {
        "Executive": {
            "title_suffix": "Executive Dashboard",
            "focus": "Focus: business impact, financial risk prioritization ($ ARR/MRR at risk), and strategic retention decisions.",
            "primary_metric": "Financial Risk & Revenue Impact",
            "show_what_if_simulator": True,
            "show_at_risk_table": False,
            "show_model_details": False,
            "badge_color": "#8b00ff"
        },
        "Business Analyst": {
            "title_suffix": "Analyst Intelligence View",
            "focus": "Focus: model evidence, directional feature drivers, segment separation metrics, and statistical validation.",
            "primary_metric": "Feature Importances & Model Evaluation",
            "show_what_if_simulator": False,
            "show_at_risk_table": True,
            "show_model_details": True,
            "badge_color": "#1677ff"
        },
        "Customer Success": {
            "title_suffix": "Customer Success Action Hub",
            "focus": "Focus: high-risk customer groups, onboarding interventions, proactive support outreach, and retention lists.",
            "primary_metric": "Actionable At-Risk Customer Watchlist",
            "show_what_if_simulator": False,
            "show_at_risk_table": True,
            "show_model_details": False,
            "badge_color": "#52c41a"
        }
    }

    return configs.get(persona_name, configs["Executive"])
