"""Regression tests for metrics that were previously wrong or misleading."""
import os
import sys
import unittest

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.anomaly_detector import detect_kpi_anomalies
from engine.confidence import calculate_confidence_score
from engine.explainability import (
    build_shap_explainer,
    encode_customer_row,
    explain_single_customer,
    global_shap_importance,
)
from engine.scoring import (
    active_watchlist,
    build_xgb_model,
    cross_validate_models,
    describe_benchmark,
    encode_features,
    simulate_contract_conversion,
    threshold_metrics,
    with_one_year_contract,
)


def load_telco():
    df = pd.read_csv(os.path.join(PROJECT_ROOT, "data", "Telco-Customer-Churn.csv"))
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.dropna().copy()
    df["Churn_Flag"] = (df["Churn"] == "Yes").astype(int)
    return df


class TestPureMetrics(unittest.TestCase):

    def setUp(self):
        self.df = pd.DataFrame({
            "customerID": ["a", "b", "c", "d"],
            "Contract": ["Month-to-month", "Month-to-month", "Month-to-month", "Two year"],
            "MonthlyCharges": [100.0, 50.0, 10.0, 20.0],
            "tenure": [1, 2, 3, 4],
            "Churn_Flag": [1, 0, 0, 0],
        })

    def test_revenue_lost_and_at_risk_are_separate(self):
        res = detect_kpi_anomalies(self.df, np.array([0.9, 0.5, 0.1, 0.0]))
        self.assertAlmostEqual(res["annual_revenue_lost"], 1200.0)
        # Active customers only: (50 * 0.5 + 10 * 0.1) * 12
        self.assertAlmostEqual(res["annual_revenue_at_risk"], 312.0)

    def test_revenue_at_risk_is_not_invented_without_probabilities(self):
        self.assertIsNone(detect_kpi_anomalies(self.df)["annual_revenue_at_risk"])

    def test_watchlist_excludes_churned_customers(self):
        risk_df = self.df.assign(Churn_Probability=[99.0, 80.0, 55.0, 10.0])
        self.assertEqual(list(active_watchlist(risk_df, 50)["customerID"]), ["b", "c"])

    def test_coin_flip_model_is_weak_evidence(self):
        conf = calculate_confidence_score(auc=0.5, recall=0.5, segment_gap=40, total_samples=7000)
        self.assertLess(conf["confidence_pct"], 40)
        self.assertEqual(conf["label"], "Weak evidence")

    def test_threshold_metrics(self):
        y, p = np.array([1, 1, 0, 0]), np.array([0.8, 0.35, 0.4, 0.1])
        self.assertEqual(threshold_metrics(y, p, 0.5)["recall"], 0.5)
        low = threshold_metrics(y, p, 0.3)
        self.assertEqual(low["recall"], 1.0)
        self.assertAlmostEqual(low["precision"], 2 / 3)
        self.assertEqual((low["tp"], low["fp"], low["tn"], low["fn"]), (2, 1, 1, 0))
        self.assertEqual(threshold_metrics(y, p, 0.9)["precision"], 0.0)

    def test_simulator_uses_active_month_to_month_only(self):
        sim = simulate_contract_conversion(
            self.df,
            probabilities=np.array([0.9, 0.5, 0.3, 0.1]),
            one_year_probabilities=np.array([0.1, 0.3, 0.2, 0.1]),
            conversion_rate=0.5,
            realized_share=0.5,
        )
        self.assertEqual(sim["active_mtm_customers"], 2)
        self.assertEqual(sim["converted"], 1)
        self.assertAlmostEqual(sim["modeled_drop"], 0.15)
        self.assertAlmostEqual(sim["retained"], 0.075)
        # 0.5 * 0.5 * (50 * 0.2 + 10 * 0.1) * 12
        self.assertAlmostEqual(sim["annual_revenue_saved"], 33.0)

    def test_benchmark_verdict_calls_a_tie_a_tie(self):
        self.assertIn("effectively tied", describe_benchmark(0.847, 0.845))
        self.assertIn("XGBoost is ahead", describe_benchmark(0.90, 0.80))
        self.assertIn("Logistic Regression is ahead", describe_benchmark(0.80, 0.90))


class TestOnTelcoData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_telco()
        cls.X = encode_features(cls.df)
        cls.y = cls.df["Churn_Flag"]
        cls.model = build_xgb_model().fit(cls.X, cls.y)
        cls.explainer = build_shap_explainer(cls.model)
        cls.cv = cross_validate_models(cls.X, cls.y, with_one_year_contract(cls.X, cls.df))

    def test_shap_direction_matches_feature_effect(self):
        shap_df = global_shap_importance(self.explainer, self.X).set_index("Feature")
        for f in ["InternetService_Fiber optic", "MonthlyCharges", "PaymentMethod_Electronic check"]:
            self.assertEqual(shap_df.loc[f, "Direction"], "raises", f)
        for f in ["tenure", "Contract_Two year"]:
            self.assertEqual(shap_df.loc[f, "Direction"], "lowers", f)

    def test_what_if_surfaces_month_to_month_contract(self):
        profile = {
            c: (self.df[c].median() if pd.api.types.is_numeric_dtype(self.df[c]) else self.df[c].mode().iloc[0])
            for c in self.df.columns.drop(["Churn", "Churn_Flag", "customerID"])
        }
        profile.update({"Contract": "Month-to-month", "tenure": 6})
        row = encode_customer_row(profile, self.X.columns)
        expl = explain_single_customer(self.explainer, self.model, row, top_n=100, raw_profile=profile)
        top = [c["feature"] for c in expl["contributions"][:3]]
        self.assertIn("Contract_Month-to-month", top)
        # One entry per original column, and nothing dropped from the total.
        self.assertEqual(len(expl["contributions"]), len(profile))
        log_odds = np.log(expl["probability"] / (1 - expl["probability"]))
        total = expl["base_value"] + sum(c["shap_value"] for c in expl["contributions"])
        self.assertAlmostEqual(total, log_odds, places=2)

    def test_out_of_fold_scores_are_honest(self):
        in_sample = self.model.predict_proba(self.X)[:, 1]
        from sklearn.metrics import roc_auc_score
        self.assertLess(roc_auc_score(self.y, self.cv["oof"]), roc_auc_score(self.y, in_sample) - 0.01)
        self.assertAlmostEqual(self.cv["xgboost_cv_auc"], 0.847, delta=0.005)
        self.assertAlmostEqual(self.cv["logreg_cv_auc"], 0.845, delta=0.005)

    def test_revenue_at_risk_is_plausible(self):
        res = detect_kpi_anomalies(self.df, self.cv["oof"])
        self.assertAlmostEqual(res["annual_revenue_lost"], 1669570, delta=1)
        self.assertTrue(700_000 < res["annual_revenue_at_risk"] < 900_000)

    def test_simulated_drop_is_below_raw_segment_gap(self):
        sim = simulate_contract_conversion(self.df, self.cv["oof"], self.cv["oof_one_year"], 0.2, 1.0)
        self.assertEqual(sim["active_mtm_customers"], 2220)
        self.assertTrue(0 < sim["modeled_drop"] < 0.25)


if __name__ == "__main__":
    unittest.main()
