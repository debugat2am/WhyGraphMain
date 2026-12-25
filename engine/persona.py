def get_persona_config(persona_name: str) -> dict:
    """
    Returns the title and focus statement for a persona.
    """
    configs = {
        "Executive": {
            "title_suffix": "Executive Dashboard",
            "focus": "Focus: business impact, financial risk prioritization ($ ARR/MRR at risk), and strategic retention decisions."
        },
        "Business Analyst": {
            "title_suffix": "Analyst Intelligence View",
            "focus": "Focus: model evidence, directional feature drivers, segment separation metrics, and statistical validation."
        },
        "Customer Success": {
            "title_suffix": "Customer Success Action Hub",
            "focus": "Focus: high-risk customer groups, onboarding interventions, proactive support outreach, and retention lists."
        }
    }

    return configs.get(persona_name, configs["Executive"])
