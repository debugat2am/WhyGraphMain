import numpy as np


def calculate_confidence_score(
    auc: float,
    recall: float = 0.5,
    segment_gap: float = 15.0,
    total_samples: int = 7000
) -> dict:
    """
    Computes a composite confidence score (60%-95%) evaluating model validation score (AUC/Recall),
    evidence separation strength (segment gap), and data volume support.
    """
    # Baseline confidence from model ROC-AUC (weighted 60%)
    model_score = auc * 100 * 0.60

    # Recall score contribution (weighted 20%)
    recall_score = recall * 100 * 0.20

    # Segment gap contribution (weighted 15%)
    # Gap of >= 20% gives max points
    gap_score = min(20.0, max(0.0, segment_gap)) / 20.0 * 15.0

    # Sample size factor (weighted 5%)
    sample_score = min(1.0, total_samples / 1000.0) * 5.0

    composite_score = model_score + recall_score + gap_score + sample_score

    # Bound within [60, 95]
    final_confidence = int(min(95, max(60, round(composite_score))))

    if final_confidence >= 85:
        confidence_label = "High Confidence Signal"
        explanation = "Supported by strong ROC-AUC performance and high statistical segment separation."
    elif final_confidence >= 75:
        confidence_label = "Moderate-High Confidence Signal"
        explanation = "Supported by reliable predictive drivers and clear risk clustering."
    else:
        confidence_label = "Moderate Confidence Signal"
        explanation = "Evidence supports targeted hypothesis; recommend monitoring secondary variables."

    return {
        "confidence_pct": final_confidence,
        "label": confidence_label,
        "explanation": explanation
    }
