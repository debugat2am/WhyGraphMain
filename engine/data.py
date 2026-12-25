from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Telco-Customer-Churn.csv"


def load_customers(path=DATA_PATH) -> pd.DataFrame:
    """Loads the Telco dataset, drops incomplete rows and adds a 0/1 Churn_Flag."""
    df = pd.read_csv(path)
    if "Churn" not in df.columns:
        raise ValueError("Churn column was not found in the dataset.")

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["Churn_Flag"] = df["Churn"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})
    df = df.dropna().copy()
    df["Churn_Flag"] = df["Churn_Flag"].astype(int)
    return df
