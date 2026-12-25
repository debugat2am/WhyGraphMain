import re

import pandas as pd
import numpy as np


def clean_feature_name(raw_name: str) -> str:
    """Formats one-hot encoded or raw feature column names for display."""
    name_map = {
        "Contract_Month-to-month": "Contract: Month-to-month",
        "Contract_One year": "Contract: One year",
        "Contract_Two year": "Contract: Two year",
        "InternetService_Fiber optic": "Internet: Fiber Optic",
        "InternetService_DSL": "Internet: DSL",
        "InternetService_No": "Internet: No Service",
        "PaymentMethod_Electronic check": "Payment: Electronic Check",
        "PaymentMethod_Mailed check": "Payment: Mailed Check",
        "PaymentMethod_Bank transfer (automatic)": "Payment: Bank Transfer",
        "PaymentMethod_Credit card (automatic)": "Payment: Credit Card",
        "TechSupport_No": "Tech Support: No",
        "TechSupport_Yes": "Tech Support: Yes",
        "TechSupport_No internet service": "Tech Support: No Internet",
        "OnlineSecurity_No": "Online Security: No",
        "OnlineSecurity_Yes": "Online Security: Yes",
        "OnlineSecurity_No internet service": "Online Security: No Internet",
        "tenure": "Tenure (Months)",
        "MonthlyCharges": "Monthly Charges ($)",
        "TotalCharges": "Total Charges ($)",
        "SeniorCitizen": "Senior Citizen"
    }
    if raw_name in name_map:
        return name_map[raw_name]
    
    # Generic replacement
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", raw_name)
    return spaced.replace("_", ": ").replace("No internet service", "No Internet")


DIMENSION_LABELS = {
    "Contract": "Contract",
    "PaymentMethod": "Payment method",
    "InternetService": "Internet service",
    "TechSupport": "Tech support",
    "OnlineSecurity": "Online security",
    "SeniorCitizen": "Senior citizen"
}

# Values that mean nothing without their column name ("No", "1").
SEGMENT_LABELS = {
    ("InternetService", "No"): "No internet",
    ("InternetService", "DSL"): "DSL internet",
    ("InternetService", "Fiber optic"): "Fiber optic internet",
    ("TechSupport", "No"): "No tech support",
    ("TechSupport", "Yes"): "Has tech support",
    ("OnlineSecurity", "No"): "No online security",
    ("OnlineSecurity", "Yes"): "Has online security",
    ("SeniorCitizen", "0"): "Under 65",
    ("SeniorCitizen", "1"): "Senior (65+)"
}


# Completes the sentence "Customers ... churn at 42.7%".
SEGMENT_PHRASES = {
    ("Contract", "Month-to-month"): "on month-to-month contracts",
    ("Contract", "One year"): "on one-year contracts",
    ("Contract", "Two year"): "on two-year contracts",
    ("PaymentMethod", "Electronic check"): "paying by electronic check",
    ("PaymentMethod", "Mailed check"): "paying by mailed check",
    ("PaymentMethod", "Bank transfer (automatic)"): "paying by automatic bank transfer",
    ("PaymentMethod", "Credit card (automatic)"): "paying by automatic credit card",
    ("InternetService", "No"): "without internet",
    ("InternetService", "DSL"): "with DSL internet",
    ("InternetService", "Fiber optic"): "with fiber optic internet",
    ("TechSupport", "No"): "without tech support",
    ("TechSupport", "Yes"): "with tech support",
    ("TechSupport", "No internet service"): "without internet",
    ("OnlineSecurity", "No"): "without online security",
    ("OnlineSecurity", "Yes"): "with online security",
    ("OnlineSecurity", "No internet service"): "without internet",
    ("SeniorCitizen", "0"): "under 65",
    ("SeniorCitizen", "1"): "aged 65 or over"
}


def segment_phrase(dimension: str, value) -> str:
    return SEGMENT_PHRASES.get((dimension, str(value)), f"in the {value} group")


def segment_label(dimension: str, value) -> str:
    """Readable name for a segment value, e.g. ("TechSupport", "No") -> "No tech support"."""
    return SEGMENT_LABELS.get((dimension, str(value)), str(value))


def get_feature_directional_impact(df: pd.DataFrame, feature: str) -> str:
    """Determines whether a feature positively or negatively correlates with churn."""
    if feature in df.columns:
        if df[feature].dtype in [np.float64, np.int64, int, float]:
            corr = df[feature].corr(df["Churn_Flag"])
            if corr > 0.05:
                return "Raises risk"
            elif corr < -0.05:
                return "Lowers risk"
            return "No clear direction"
    
    # Check if it's a one-hot encoded column split by '_'
    if "_" in feature:
        parts = feature.split("_", 1)
        base_col, val = parts[0], parts[1]
        if base_col in df.columns:
            sub_df = df[df[base_col].astype(str) == val]
            other_df = df[df[base_col].astype(str) != val]
            if len(sub_df) > 0 and len(other_df) > 0:
                sub_rate = sub_df["Churn_Flag"].mean()
                other_rate = other_df["Churn_Flag"].mean()
                if sub_rate > other_rate + 0.05:
                    return "Raises risk"
                elif sub_rate < other_rate - 0.05:
                    return "Lowers risk"
    return "No clear direction"


def analyze_feature_importance(importance_df: pd.DataFrame, df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Refines XGBoost feature importance table with human-readable titles and directional impact."""
    top_features = importance_df.head(top_n).copy()
    top_features["Clean_Feature"] = top_features["Feature"].apply(clean_feature_name)
    top_features["Impact"] = top_features["Feature"].apply(lambda f: get_feature_directional_impact(df, f))
    return top_features


def analyze_segment_churn(df: pd.DataFrame, selected_segment: str) -> dict:
    """Calculates churn breakdown for a selected categorical segment column."""
    if selected_segment not in df.columns:
        return {
            "segment_df": pd.DataFrame(),
            "highest_segment": "N/A",
            "highest_rate": 0.0,
            "lowest_segment": "N/A",
            "lowest_rate": 0.0,
            "gap": 0.0
        }

    segment_data = (
        df.groupby(selected_segment)
        .agg(
            Customers=("Churn_Flag", "count"),
            Churned=("Churn_Flag", "sum"),
            Churn_Rate=("Churn_Flag", "mean")
        )
        .reset_index()
    )

    segment_data["Churn_Rate"] *= 100
    segment_data = segment_data.sort_values("Churn_Rate", ascending=False)

    highest_row = segment_data.iloc[0]
    lowest_row = segment_data.iloc[-1]

    highest_name = str(highest_row[selected_segment])
    lowest_name = str(lowest_row[selected_segment])
    highest_rate = float(highest_row["Churn_Rate"])
    lowest_rate = float(lowest_row["Churn_Rate"])
    gap = highest_rate - lowest_rate

    return {
        "segment_df": segment_data,
        "highest_segment": highest_name,
        "highest_rate": highest_rate,
        "lowest_segment": lowest_name,
        "lowest_rate": lowest_rate,
        "gap": gap
    }


def extract_evidence_insights(df: pd.DataFrame, selected_segment: str = None) -> list:
    """Evidence statements computed from the data, starting with the selected dimension."""
    dimensions = ["Contract", "PaymentMethod", "TechSupport"]
    if selected_segment:
        dimensions = [selected_segment] + [d for d in dimensions if d != selected_segment]

    evidence = []
    for dimension in dimensions:
        if dimension not in df.columns:
            continue
        seg = analyze_segment_churn(df, dimension)
        name = DIMENSION_LABELS.get(dimension, dimension)
        evidence.append({
            "category": name,
            "badge": name,
            "text": (
                f"Customers <b>{segment_phrase(dimension, seg['highest_segment'])}</b> churn at "
                f"<b>{seg['highest_rate']:.1f}%</b>, against <b>{seg['lowest_rate']:.1f}%</b> for those "
                f"<b>{segment_phrase(dimension, seg['lowest_segment'])}</b>."
            )
        })

    if "tenure" in df.columns:
        early, late = df[df["tenure"] <= 12], df[df["tenure"] > 36]
        if len(early) > 0 and len(late) > 0:
            evidence.insert(1, {
                "category": "Tenure",
                "badge": "Tenure",
                "text": (
                    f"Customers in their <b>first year</b> churn at <b>{early['Churn_Flag'].mean() * 100:.1f}%</b>, "
                    f"against <b>{late['Churn_Flag'].mean() * 100:.1f}%</b> after three years."
                )
            })

    return evidence


def strongest_segments(df: pd.DataFrame, dimensions=None) -> list:
    """The highest-churn group in each dimension, worst first. Drives the why graph."""
    rows = []
    for dimension in dimensions or ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"]:
        if dimension in df.columns:
            top = analyze_segment_churn(df, dimension)["segment_df"].iloc[0]
            rows.append({
                "dimension": DIMENSION_LABELS.get(dimension, dimension),
                "segment": segment_label(dimension, top[dimension]),
                "customers": int(top["Customers"]),
                "churned": int(top["Churned"]),
                "churn_rate": float(top["Churn_Rate"])
            })
    return sorted(rows, key=lambda r: r["churn_rate"], reverse=True)


def derive_recommended_intervention(row: pd.Series) -> str:
    """Derives a customer-specific operational intervention recommendation for Customer Success."""
    contract = str(row.get("Contract", ""))
    tenure = float(row.get("tenure", 0))
    payment = str(row.get("PaymentMethod", ""))
    support = str(row.get("TechSupport", ""))
    prob = float(row.get("Churn_Probability", 0))

    if prob >= 70.0:
        if "Month-to-month" in contract:
            return "Offer 15% Annual Contract Discount & VIP Retention Call"
        elif tenure <= 12:
            return "Schedule Immediate Executive Onboarding Review"
        elif "Electronic check" in payment:
            return "Prompt Auto-Pay Transition ($10 Bill Credit)"
        else:
            return "Assign Dedicated CSM for Proactive Account Review"
    elif prob >= 50.0:
        # Exact match: "No internet service" customers can't use tech support.
        if support == "No":
            return "Offer Complimentary 3-Month TechSupport Upgrade"
        elif tenure <= 12:
            return "Send Proactive Product Adoption & Training Check-in"
        else:
            return "Send Targeted Loyalty Incentive & Account Survey"
    else:
        return "Standard Account Nurture & Quarterly Satisfaction Survey"
