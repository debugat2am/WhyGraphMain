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
    """
    if explainer is None:
        return pd.DataFrame(columns=["Feature", "Mean_Abs_SHAP", "Mean_SHAP"])

    sample = X.sample(min(sample_size, len(X)), random_state=42) if len(X) > sample_size else X
    shap_values = explainer.shap_values(sample)
    shap_values = np.array(shap_values)

    result = pd.DataFrame({
        "Feature": X.columns,
        "Mean_Abs_SHAP": np.abs(shap_values).mean(axis=0),
        "Mean_SHAP": shap_values.mean(axis=0)
    })

    result = result.sort_values("Mean_Abs_SHAP", ascending=False).reset_index(drop=True)
    return result


def explain_single_customer(explainer, model, X_row: pd.DataFrame, top_n: int = 6) -> dict:
    """
    Explains one customer's predicted churn probability using real SHAP
    contribution values. Returns the predicted probability, the model's
    base rate, and the top contributing features (signed, so callers can
    show which factors push risk up vs. down).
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
        "Feature": X_row.columns,
        "Value": X_row.iloc[0].values,
        "SHAP": shap_values
    })

    # Only show features that are actually "on" (1) for one-hot columns,
    # or any nonzero numeric feature -- avoids listing 20 irrelevant
    # "Feature_X = 0" rows for a one-hot encoded dataset.
    contrib_df = contrib_df[contrib_df["Value"] != 0]
    contrib_df["Abs_SHAP"] = contrib_df["SHAP"].abs()
    contrib_df = contrib_df.sort_values("Abs_SHAP", ascending=False).head(top_n)

    contributions = [
        {
            "feature": row["Feature"],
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
