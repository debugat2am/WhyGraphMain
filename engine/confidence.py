import numpy as np


def calculate_confidence_score(
    auc: float,
    recall: float = 0.5,
    segment_gap: float = 15.0,
    total_samples: int = 7000
) -> dict:
    """
    Scores from 0 to 95 how well the evidence supports the findings, combining how
    good the model is, how many churners it finds, how far apart the customer groups
    are, and how much data there is. A rule of thumb, not a probability.
    """
    # Model skill above chance (weighted 60%): AUC 0.5 is a coin flip and earns nothing
    model_score = max(0.0, (auc - 0.5) / 0.5) * 100 * 0.60

    # Recall score contribution (weighted 20%)
    recall_score = recall * 100 * 0.20

    # Segment gap contribution (weighted 15%)
    # Gap of >= 20% gives max points
    gap_score = min(20.0, max(0.0, segment_gap)) / 20.0 * 15.0

    # Sample size factor (weighted 5%)
    sample_score = min(1.0, total_samples / 1000.0) * 5.0

    composite_score = model_score + recall_score + gap_score + sample_score

    # Cap at 95 (never certain); no floor, so weak evidence shows as weak
    final_confidence = int(min(95, max(0, round(composite_score))))

    if final_confidence >= 85:
        confidence_label = "Strong evidence"
        explanation = "The model is good at spotting customers who leave, and the groups clearly differ."
    elif final_confidence >= 75:
        confidence_label = "Good evidence"
        explanation = "The model works well and the groups differ, so this is a solid basis for a plan."
    elif final_confidence >= 60:
        confidence_label = "Fair evidence"
        explanation = "Good enough to choose where to start. Try any action on a small group before rolling it out."
    else:
        confidence_label = "Weak evidence"
        explanation = "The model or the difference between groups is too weak to act on. Gather more data first."

    return {
        "confidence_pct": final_confidence,
        "label": confidence_label,
        "explanation": explanation
    }
