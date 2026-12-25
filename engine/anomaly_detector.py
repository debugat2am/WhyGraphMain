import pandas as pd
import numpy as np


def detect_kpi_anomalies(df: pd.DataFrame, churn_probability=None) -> dict:
    """
    Analyzes dataset to detect business health KPIs, churn anomalies,
    and high-risk baseline signals.

    churn_probability: one churn probability (0-1) per row of df, ideally
    out-of-fold. Without it, annual_revenue_at_risk is None rather than a guess.
    """
    total_customers = len(df)
    if total_customers == 0:
        return {
            "total_customers": 0,
            "churned_customers": 0,
            "churn_rate": 0.0,
            "avg_tenure": 0.0,
            "avg_monthly_charge": 0.0,
            "annual_revenue_lost": 0.0,
            "annual_revenue_at_risk": 0.0,
            "status_level": "info",
            "message": "No customer data available.",
            "top_anomalous_segments": []
        }

    churned_customers = int(df["Churn_Flag"].sum())
    churn_rate = float((churned_customers / total_customers) * 100)
    avg_tenure = float(df["tenure"].mean()) if "tenure" in df.columns else 0.0
    avg_monthly_charge = float(df["MonthlyCharges"].mean()) if "MonthlyCharges" in df.columns else 0.0
    
    # Revenue lost = charges of customers who already churned.
    # Revenue at risk = active customers' charges weighted by churn probability.
    total_monthly_revenue = float(df["MonthlyCharges"].sum()) if "MonthlyCharges" in df.columns else 0.0
    churned_monthly_revenue = float(df[df["Churn_Flag"] == 1]["MonthlyCharges"].sum()) if "MonthlyCharges" in df.columns else 0.0
    annual_revenue_lost = churned_monthly_revenue * 12
    annual_revenue_at_risk = None
    if churn_probability is not None and "MonthlyCharges" in df.columns:
        active = (df["Churn_Flag"] == 0).values
        expected_loss = df["MonthlyCharges"].values * np.asarray(churn_probability)
        annual_revenue_at_risk = float(expected_loss[active].sum() * 12)

    # Determine status level based on churn rate anomaly thresholds
    if churn_rate >= 25.0:
        status_level = "warning"
        message = f"⚠️ Significant churn signal detected: {churn_rate:.2f}% of customers have churned."
    elif churn_rate >= 15.0:
        status_level = "info"
        message = f"⚠️ Elevated churn detected: {churn_rate:.2f}%."
    else:
        status_level = "success"
        message = f"✅ Churn currently appears within a lower-risk range: {churn_rate:.2f}%."

    # Scan categorical segments for extreme churn anomalies (>1.4x baseline churn rate)
    anomalous_segments = []
    segment_cols = ["Contract", "PaymentMethod", "InternetService", "TechSupport", "OnlineSecurity"]
    for col in segment_cols:
        if col in df.columns:
            grouped = df.groupby(col)["Churn_Flag"].agg(["count", "mean"]).reset_index()
            grouped["churn_pct"] = grouped["mean"] * 100
            high_anomalies = grouped[grouped["churn_pct"] > (churn_rate * 1.3)]
            for _, row in high_anomalies.iterrows():
                anomalous_segments.append({
                    "dimension": col,
                    "segment": str(row[col]),
                    "churn_rate": float(row["churn_pct"]),
                    "count": int(row["count"])
                })

    # Sort anomalies by highest churn rate
    anomalous_segments.sort(key=lambda x: x["churn_rate"], reverse=True)

    return {
        "total_customers": total_customers,
        "churned_customers": churned_customers,
        "churn_rate": churn_rate,
        "avg_tenure": avg_tenure,
        "avg_monthly_charge": avg_monthly_charge,
        "total_monthly_revenue": total_monthly_revenue,
        "churned_monthly_revenue": churned_monthly_revenue,
        "annual_revenue_lost": annual_revenue_lost,
        "annual_revenue_at_risk": annual_revenue_at_risk,
        "status_level": status_level,
        "message": message,
        "anomalous_segments": anomalous_segments
    }
