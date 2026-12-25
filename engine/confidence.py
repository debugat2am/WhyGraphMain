import numpy as np


def calculate_confidence_score(
    auc: float,
    recall: float = 0.5,
    segment_gap: float = 15.0,
    total_samples: int = 7000
) -> dict:
    """
    Computes a composite confidence score (0%-95%) evaluating model validation score (AUC/Recall),
    evidence separation strength (segment gap), and data volume support.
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
        confidence_label = "High Confidence Signal"
        explanation = "Supported by strong ROC-AUC performance and high statistical segment separation."
    elif final_confidence >= 75:
        confidence_label = "Moderate-High Confidence Signal"
        explanation = "Supported by reliable predictive drivers and clear risk clustering."
    elif final_confidence >= 60:
        confidence_label = "Moderate Confidence Signal"
        explanation = "Evidence supports targeted hypothesis; recommend monitoring secondary variables."
    else:
        confidence_label = "Low Confidence Signal"
        explanation = "Model or segment evidence is weak; gather more signals before acting on it."

    return {
        "confidence_pct": final_confidence,
        "label": confidence_label,
        "explanation": explanation
    }
