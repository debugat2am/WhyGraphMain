import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Customers at or above this churn probability are flagged unless the user changes it.
# Low on purpose: missing a churner usually costs more than an unneeded call.
DEFAULT_THRESHOLD = 0.30

# AUC differences smaller than this are treated as a tie.
AUC_TIE_MARGIN = 0.01


def build_xgb_model() -> XGBClassifier:
    return XGBClassifier(
        n_estimators=180,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=4
    )


def build_logreg_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))


def encode_features(data: pd.DataFrame) -> pd.DataFrame:
    """One-hot encodes the raw customer table into the model's feature space."""
    X = data.drop(columns=["Churn", "Churn_Flag", "customerID"], errors="ignore")
    X = pd.get_dummies(X, drop_first=True)
    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


def with_one_year_contract(X: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Copy of X in which month-to-month customers hold a one-year contract instead."""
    X_new = X.copy()
    if "Contract" in data.columns:
        is_mtm = (data["Contract"] == "Month-to-month").values
        for col in X.columns:
            if col.startswith("Contract_"):
                X_new.loc[is_mtm, col] = (col == "Contract_One year")
    return X_new


def cross_validate_models(X: pd.DataFrame, y: pd.Series, X_one_year: pd.DataFrame) -> dict:
    """
    5-fold cross-validation. Every customer is scored by a model that never saw
    them in training, both as they are ("oof") and as if they held a one-year
    contract ("oof_one_year"). Also returns mean CV AUC for XGBoost and the
    Logistic Regression baseline.
    """
    oof = np.zeros(len(X))
    oof_one_year = np.zeros(len(X))
    xgb_aucs, logreg_aucs = [], []

    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, test_idx in folds.split(X, y):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

        xgb = build_xgb_model().fit(X_train, y_train)
        oof[test_idx] = xgb.predict_proba(X_test)[:, 1]
        oof_one_year[test_idx] = xgb.predict_proba(X_one_year.iloc[test_idx])[:, 1]
        xgb_aucs.append(roc_auc_score(y_test, oof[test_idx]))

        logreg = build_logreg_model().fit(X_train, y_train)
        logreg_aucs.append(roc_auc_score(y_test, logreg.predict_proba(X_test)[:, 1]))

    return {
        "oof": oof,
        "oof_one_year": oof_one_year,
        "xgboost_cv_auc": float(np.mean(xgb_aucs)),
        "logreg_cv_auc": float(np.mean(logreg_aucs))
    }


def threshold_metrics(y_true, probabilities, threshold: float) -> dict:
    """Recall, precision and confusion counts when flagging probability >= threshold."""
    labels = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, labels, labels=[0, 1]).ravel()
    return {
        "recall": float(recall_score(y_true, labels, zero_division=0)),
        "precision": float(precision_score(y_true, labels, zero_division=0)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "test_samples": int(len(labels))
    }


def describe_benchmark(xgb_auc: float, logreg_auc: float) -> str:
    """Plain-language verdict on the cross-validated model comparison."""
    diff = xgb_auc - logreg_auc
    if abs(diff) < AUC_TIE_MARGIN:
        return "XGBoost and Logistic Regression are effectively tied on cross-validated ROC-AUC"
    leader = "XGBoost" if diff > 0 else "Logistic Regression"
    return f"{leader} is ahead by {abs(diff):.3f} on cross-validated ROC-AUC"


def active_watchlist(risk_df: pd.DataFrame, min_risk_pct: float) -> pd.DataFrame:
    """Customers who have not churned and meet the risk filter, riskiest first."""
    keep = (risk_df["Churn_Flag"] == 0) & (risk_df["Churn_Probability"] >= min_risk_pct)
    return risk_df[keep].sort_values("Churn_Probability", ascending=False)


def simulate_contract_conversion(
    df: pd.DataFrame,
    probabilities,
    one_year_probabilities,
    conversion_rate: float,
    realized_share: float
) -> dict:
    """
    Projects revenue kept by moving a random share of active month-to-month
    customers to one-year contracts. The churn drop is the model's own estimate
    with every other customer attribute held fixed; realized_share is the
    assumed fraction of that drop actually caused by the contract itself.
    """
    target = ((df["Contract"] == "Month-to-month") & (df["Churn_Flag"] == 0)).values
    drop = (np.asarray(probabilities) - np.asarray(one_year_probabilities))[target]
    charges = df["MonthlyCharges"].values[target]
    customers = int(target.sum())
    scale = conversion_rate * realized_share

    return {
        "active_mtm_customers": customers,
        "converted": int(round(customers * conversion_rate)),
        "modeled_drop": float(drop.mean()) if customers else 0.0,
        "retained": float(drop.sum() * scale),
        "annual_revenue_saved": float((drop * charges).sum() * 12 * scale)
    }
