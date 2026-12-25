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
    return raw_name.replace("_", ": ").replace("No internet service", "No Internet")


def get_feature_directional_impact(df: pd.DataFrame, feature: str) -> str:
    """Determines whether a feature positively or negatively correlates with churn."""
    if feature in df.columns:
        if df[feature].dtype in [np.float64, np.int64, int, float]:
            corr = df[feature].corr(df["Churn_Flag"])
            if corr > 0.05:
                return "🔴 Increases Risk"
            elif corr < -0.05:
                return "🟢 Decreases Risk"
            return "🟡 Neutral Impact"
    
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
                    return "🔴 Increases Risk"
                elif sub_rate < other_rate - 0.05:
                    return "🟢 Decreases Risk"
    return "🟡 Moderate Signal"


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
    """Dynamically generates structured evidence statements with category badges and clear formatting."""
    evidence_lines = []

    # Dynamic selected segment insight first if provided
    if selected_segment and selected_segment in df.columns:
        seg_res = analyze_segment_churn(df, selected_segment)
        evidence_lines.append({
            "category": f"Focused Dimension ({selected_segment})",
            "badge": "🎯 Focus Segment",
            "text": f"<b>{seg_res['highest_segment']}</b> exhibits <b>{seg_res['highest_rate']:.1f}%</b> churn rate vs <b>{seg_res['lowest_rate']:.1f}%</b> for <b>{seg_res['lowest_segment']}</b>."
        })

    # Contract evidence
    if "Contract" in df.columns:
        contract_churn = df.groupby("Contract")["Churn_Flag"].mean().mul(100).sort_values(ascending=False)
        if len(contract_churn) >= 2:
            evidence_lines.append({
                "category": "Contract Commitment",
                "badge": "📌 Contract Risk",
                "text": f"<b>{contract_churn.index[0]}</b> customers show <b>{contract_churn.iloc[0]:.1f}%</b> churn rate vs <b>{contract_churn.iloc[-1]:.1f}%</b> for <b>{contract_churn.index[-1]}</b>."
            })

    # Tenure evidence
    if "tenure" in df.columns:
        early_cust = df[df["tenure"] <= 12]
        late_cust = df[df["tenure"] > 36]
        if len(early_cust) > 0 and len(late_cust) > 0:
            early_rate = early_cust["Churn_Flag"].mean() * 100
            late_rate = late_cust["Churn_Flag"].mean() * 100
            evidence_lines.append({
                "category": "Tenure Risk Window",
                "badge": "⏱️ Early Tenure",
                "text": f"First-year customers experience <b>{early_rate:.1f}%</b> churn rate vs <b>{late_rate:.1f}%</b> among long-term (3+ yrs) customers."
            })

    # Payment Method evidence
    if "PaymentMethod" in df.columns:
        pm_churn = df.groupby("PaymentMethod")["Churn_Flag"].mean().mul(100).sort_values(ascending=False)
        if len(pm_churn) >= 1:
            evidence_lines.append({
                "category": "Payment Method Friction",
                "badge": "💳 Payment Channel",
                "text": f"<b>{pm_churn.index[0]}</b> users lead churn at <b>{pm_churn.iloc[0]:.1f}%</b> churn rate."
            })

    # Tech Support evidence
    if "TechSupport" in df.columns:
        ts_churn = df.groupby("TechSupport")["Churn_Flag"].mean().mul(100).sort_values(ascending=False)
        if len(ts_churn) >= 1:
            evidence_lines.append({
                "category": "Support Vulnerability",
                "badge": "🛠️ Tech Support",
                "text": f"Customers in the <b>{ts_churn.index[0]} TechSupport</b> group exhibit <b>{ts_churn.iloc[0]:.1f}%</b> churn rate."
            })

    return evidence_lines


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
