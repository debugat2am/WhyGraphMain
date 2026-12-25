import numpy as np
import pandas as pd

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False


def build_shap_explainer(model):
    """
    Builds a SHAP TreeExplainer for the trained XGBoost model.
    Returns None if the shap library isn't installed, so callers can
    fall back to the correlation-based heuristic in root_cause.py.
    """
    if not SHAP_AVAILABLE:
        return None
    try:
        return shap.TreeExplainer(model)
    except Exception:
        return None


def global_shap_importance(explainer, X: pd.DataFrame, sample_size: int = 1000) -> pd.DataFrame:
    """
    Computes mean absolute SHAP value per feature across a sample of the
    dataset -- a real (not heuristic) measure of how much each feature
    moves the model's churn prediction, in either direction.

    Direction comes from the correlation between a feature's value and its SHAP
    value: does having more of it push risk up or down? (The average SHAP value
    can't answer that; it mostly reflects how common the feature is.)
    """
    if explainer is None:
        return pd.DataFrame(columns=["Feature", "Mean_Abs_SHAP", "Value_SHAP_Corr", "Direction"])

    sample = X.sample(min(sample_size, len(X)), random_state=42) if len(X) > sample_size else X
    shap_values = explainer.shap_values(sample)
    shap_values = np.array(shap_values)

    values = sample.to_numpy(dtype=float)
    correlations = [
        np.corrcoef(values[:, i], shap_values[:, i])[0, 1]
        if values[:, i].std() > 0 and shap_values[:, i].std() > 0 else 0.0
        for i in range(values.shape[1])
    ]

    result = pd.DataFrame({
        "Feature": X.columns,
        "Mean_Abs_SHAP": np.abs(shap_values).mean(axis=0),
        "Value_SHAP_Corr": correlations
    })
    result["Direction"] = np.select(
        [result["Value_SHAP_Corr"] > 0.1, result["Value_SHAP_Corr"] < -0.1],
        ["raises", "lowers"],
        default="mixed"
    )

    result = result.sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    return result


def _original_column(encoded_name: str, raw_columns) -> str:
    """Maps an encoded column ("Contract_One year") back to its raw one ("Contract")."""
    matches = [c for c in raw_columns if encoded_name == c or encoded_name.startswith(f"{c}_")]
    return max(matches, key=len) if matches else encoded_name


def explain_single_customer(
    explainer,
    model,
    X_row: pd.DataFrame,
    top_n: int = 6,
    raw_profile: dict = None
) -> dict:
    """
    Explains one customer's predicted churn probability using real SHAP
    contribution values. Returns the predicted probability, the model's
    base rate, and the top contributing features (signed, so callers can
    show which factors push risk up vs. down).

    With raw_profile, SHAP values are summed per original column. This matters
    because a one-hot baseline category (e.g. month-to-month) is encoded as all
    zeros, so its effect lives entirely in columns whose value is 0.
    """
    probability = float(model.predict_proba(X_row)[:, 1][0])

    if explainer is None:
        return {
            "probability": probability,
            "base_value": None,
            "contributions": [],
            "source": "heuristic"
        }

    shap_values = explainer.shap_values(X_row)
    shap_values = np.array(shap_values).flatten()
    base_value = explainer.expected_value
    if isinstance(base_value, (list, np.ndarray)):
        base_value = float(np.array(base_value).flatten()[0])

    contrib_df = pd.DataFrame({
        "Feature": [_original_column(c, raw_profile or {}) for c in X_row.columns],
        "SHAP": shap_values
    })
    contrib_df = contrib_df.groupby("Feature", as_index=False)["SHAP"].sum()

    def label(feature):
        # Categorical values are shown as "Column_value", matching the encoded names.
        value = (raw_profile or {}).get(feature)
        return f"{feature}_{value}" if isinstance(value, str) else feature

    contrib_df["Abs_SHAP"] = contrib_df["SHAP"].abs()
    contrib_df = contrib_df.sort_values("Abs_SHAP", ascending=False).head(top_n)

    contributions = [
        {
            "feature": label(row["Feature"]),
            "shap_value": float(row["SHAP"]),
            "direction": "increases" if row["SHAP"] > 0 else "decreases"
        }
        for _, row in contrib_df.iterrows()
    ]

    return {
        "probability": probability,
        "base_value": float(base_value) if base_value is not None else None,
        "contributions": contributions,
        "source": "shap"
    }


def encode_customer_row(raw_profile: dict, model_columns) -> pd.DataFrame:
    """
    Encodes a raw customer profile (plain field: value dict, e.g.
    {"Contract": "Month-to-month", "tenure": 5, ...}) into the same
    one-hot column space the model was trained on, so a hypothetical
    "what-if" customer can be scored by the live model.
    """
    row = pd.DataFrame([raw_profile])
    row_encoded = pd.get_dummies(row)

    # Align to the exact training column space: add any missing dummy
    # columns as 0, drop anything the model was never trained on, and
    # preserve training column order (XGBoost needs consistent order).
    aligned = pd.DataFrame(0, index=row_encoded.index, columns=model_columns)
    for col in row_encoded.columns:
        if col in aligned.columns:
            aligned[col] = row_encoded[col].values

    aligned = aligned.astype(float)
    return aligned
