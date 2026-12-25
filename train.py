"""
Trains the churn model and saves everything the app needs to models/.

    python train.py

Run it again whenever the dataset or the model settings change.
"""
import argparse

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from engine.anomaly_detector import detect_kpi_anomalies
from engine.artifacts import MODEL_DIR, data_fingerprint, save_artifacts
from engine.data import load_customers
from engine.scoring import (
    build_logreg_model,
    build_xgb_model,
    cross_validate_models,
    encode_features,
    threshold_metrics,
    with_one_year_contract,
)


def train(model_dir=MODEL_DIR) -> dict:
    df = load_customers()
    X, y = encode_features(df), df["Churn_Flag"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = build_xgb_model().fit(X_train, y_train)
    logreg = build_logreg_model().fit(X_train, y_train)

    # Out-of-fold scores: every customer is scored by a model that never saw them.
    cv = cross_validate_models(X, y, with_one_year_contract(X, df))

    scores = pd.DataFrame({
        "customerID": df["customerID"].values,
        "oof": cv["oof"],
        "oof_one_year": cv["oof_one_year"],
        "xgb": model.predict_proba(X)[:, 1],
        "logreg": logreg.predict_proba(X)[:, 1],
        "holdout": X.index.isin(X_test.index).astype(int),
    })
    holdout = scores["holdout"] == 1
    y_holdout = y.values[holdout]
    kpis = detect_kpi_anomalies(df, cv["oof"])

    metrics = {
        "data_sha256": data_fingerprint(),
        "customers": len(df),
        "holdout_customers": int(holdout.sum()),
        "xgboost_cv_auc": round(cv["xgboost_cv_auc"], 4),
        "logreg_cv_auc": round(cv["logreg_cv_auc"], 4),
        "xgboost_holdout_auc": round(float(roc_auc_score(y_holdout, scores["xgb"][holdout])), 4),
        "annual_revenue_lost": round(kpis["annual_revenue_lost"]),
        "annual_revenue_at_risk": round(kpis["annual_revenue_at_risk"]),
        "holdout_by_threshold": {
            f"{t:.1f}": {
                name: {
                    k: round(threshold_metrics(y_holdout, scores[col][holdout], t)[k], 3)
                    for k in ("recall", "precision")
                }
                for name, col in (("xgboost", "xgb"), ("logreg", "logreg"))
            }
            for t in (0.5, 0.3)
        },
    }
    save_artifacts(model, scores, metrics, model_dir)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", default=MODEL_DIR)
    args = parser.parse_args()
    for key, value in train(args.output_dir).items():
        print(f"{key}: {value}")
