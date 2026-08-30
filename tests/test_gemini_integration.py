import os
import sys
import unittest
from unittest.mock import MagicMock, patch
import pandas as pd
import numpy as np

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.anomaly_detector import detect_kpi_anomalies
from engine.root_cause import (
    clean_feature_name,
    get_feature_directional_impact,
    analyze_segment_churn,
    extract_evidence_insights,
    derive_recommended_intervention
)
from engine.confidence import calculate_confidence_score
from engine.persona import get_persona_config
from engine.recommendations import generate_recommendations
from engine.report import generate_html_report
from llm.chat_assistant import _build_context_block, answer_question
from llm.narrative import generate_narrative


class TestWhyGraphEngineAndGeminiIntegration(unittest.TestCase):

    def setUp(self):
        # Sample test data simulating Telco Churn DataFrame
        self.sample_df = pd.DataFrame({
            "customerID": ["001", "002", "003", "004", "005"],
            "Contract": ["Month-to-month", "Month-to-month", "One year", "Two year", "Month-to-month"],
            "MonthlyCharges": [70.0, 85.0, 45.0, 20.0, 90.0],
            "TotalCharges": [70.0, 170.0, 540.0, 480.0, 90.0],
            "tenure": [1, 2, 12, 24, 1],
            "PaymentMethod": ["Electronic check", "Electronic check", "Mailed check", "Credit card", "Electronic check"],
            "InternetService": ["Fiber optic", "Fiber optic", "DSL", "No", "Fiber optic"],
            "TechSupport": ["No", "No", "Yes", "No internet service", "No"],
            "OnlineSecurity": ["No", "No", "Yes", "No internet service", "No"],
            "SeniorCitizen": [0, 1, 0, 0, 1],
            "Churn": ["Yes", "Yes", "No", "No", "Yes"],
            "Churn_Flag": [1, 1, 0, 0, 1]
        })

        self.sample_context = {
            "persona": "Executive",
            "total_customers": 5,
            "churn_rate": 60.0,
            "annual_revenue_at_risk": 2940.0,
            "auc": 0.852,
            "recall": 0.750,
            "benchmark": {
                "xgboost_auc": 0.852,
                "logreg_auc": 0.801
            },
            "selected_dimension": "Contract",
            "highest_segment": "Month-to-month",
            "highest_rate": 100.0,
            "lowest_segment": "Two year",
            "lowest_rate": 0.0,
            "top_feature": "Contract: Month-to-month",
            "top_shap_features": ["Contract: Month-to-month", "Tenure (Months)", "Monthly Charges ($)"],
            "anomalous_segments": [
                {"dimension": "Contract", "segment": "Month-to-month", "churn_rate": 100.0, "count": 3}
            ],
            "evidence_items": [
                {"category": "Contract Risk", "badge": "📌 Contract", "text": "Month-to-month churn is 100%."}
            ]
        }

    def test_anomaly_detection(self):
        result = detect_kpi_anomalies(self.sample_df)
        self.assertEqual(result["total_customers"], 5)
        self.assertEqual(result["churned_customers"], 3)
        self.assertAlmostEqual(result["churn_rate"], 60.0)
        self.assertEqual(result["status_level"], "warning")
        self.assertGreater(len(result["anomalous_segments"]), 0)

    def test_root_cause_and_segment_analysis(self):
        cleaned = clean_feature_name("Contract_Month-to-month")
        self.assertEqual(cleaned, "Contract: Month-to-month")

        seg_res = analyze_segment_churn(self.sample_df, "Contract")
        self.assertEqual(seg_res["highest_segment"], "Month-to-month")
        self.assertAlmostEqual(seg_res["highest_rate"], 100.0)
        self.assertEqual(seg_res["lowest_segment"], "Two year")
        self.assertAlmostEqual(seg_res["lowest_rate"], 0.0)
        self.assertAlmostEqual(seg_res["gap"], 100.0)

        evidence = extract_evidence_insights(self.sample_df, "Contract")
        self.assertGreater(len(evidence), 0)

    def test_confidence_scoring(self):
        conf = calculate_confidence_score(auc=0.85, recall=0.75, segment_gap=20.0, total_samples=5000)
        self.assertGreaterEqual(conf["confidence_pct"], 60)
        self.assertLessEqual(conf["confidence_pct"], 95)
        self.assertIn("label", conf)
        self.assertIn("explanation", conf)

    def test_persona_configs(self):
        for p in ["Executive", "Business Analyst", "Customer Success"]:
            config = get_persona_config(p)
            self.assertIn("title_suffix", config)
            self.assertIn("focus", config)
            self.assertIn("badge_color", config)

    def test_recommendations(self):
        anomaly_info = {"annual_revenue_at_risk": 500000.0}
        segment_info = {"highest_segment": "Month-to-month", "highest_rate": 45.0}
        for p in ["Executive", "Business Analyst", "Customer Success"]:
            recs = generate_recommendations(p, segment_info, anomaly_info)
            self.assertEqual(len(recs), 4)

    def test_context_block_builder(self):
        context_block = _build_context_block(self.sample_context)
        self.assertIn("Executive", context_block)
        self.assertIn("60.00%", context_block)
        self.assertIn("$2,940", context_block)
        self.assertIn("0.852", context_block)
        self.assertIn("Month-to-month", context_block)

    def test_gemini_chat_no_key(self):
        with patch.dict(os.environ, {}, clear=True):
            result = answer_question("Why is churn high?", self.sample_context)
            self.assertIn("Gemini API Key Required", result["answer"])
            self.assertEqual(result["source"], "Gemini API (Not Configured)")
            self.assertIn("error", result)

    def test_gemini_narrative_no_key(self):
        with patch.dict(os.environ, {}, clear=True):
            for p in ["Executive", "Business Analyst", "Customer Success"]:
                narrative = generate_narrative(
                    persona=p,
                    anomaly_info={"churn_rate": 25.0, "annual_revenue_at_risk": 100000.0},
                    segment_info={"highest_segment": "Month-to-month", "highest_rate": 40.0, "lowest_segment": "Two year", "lowest_rate": 5.0},
                    auc=0.84,
                    recall=0.72,
                    selected_dimension="Contract"
                )
                self.assertEqual(narrative["insight_title"], "Gemini API Key Required")
                self.assertIn("Gemini API key", narrative["insight_body"])
                self.assertEqual(narrative["source"], "Gemini API (Not Configured)")
                self.assertIn("error", narrative)

    def test_gemini_chat_with_mock(self):
        mock_response = MagicMock()
        mock_response.text = "Based on the dashboard metrics, **Month-to-month** contracts drive the highest risk with **$2,940** revenue at risk."

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake_test_key", "GEMINI_MODEL": "gemini-3.6-flash"}):
            with patch("google.genai.Client", return_value=mock_client):
                result = answer_question("Why is churn high?", self.sample_context)
                self.assertIn("Month-to-month", result["answer"])
                self.assertEqual(result["source"], "Gemini API (gemini-3.6-flash)")
                mock_client.models.generate_content.assert_called_once()

    def test_gemini_chat_error_handling(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake_test_key"}):
            with patch("google.genai.Client", side_effect=Exception("API Connection Failed")):
                result = answer_question("Why is churn high?", self.sample_context)
                self.assertIn("Gemini Request Failed", result["answer"])
                self.assertIn("API Connection Failed", result["answer"])
                self.assertEqual(result["source"], "Gemini API (Error)")

    def test_gemini_narrative_with_mock(self):
        json_output = (
            '{"insight_title": "Critical Churn Alert for Executives", '
            '"insight_body": "Elevated churn in <b>Month-to-month</b> accounts threatens <b>$2,940</b> in revenue.", '
            '"summary_text": "Overall churn is 60.00%. Targeted retention is urgent."}'
        )
        mock_response = MagicMock()
        mock_response.text = json_output

        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = mock_response

        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake_test_key", "GEMINI_MODEL": "gemini-3.6-flash"}):
            with patch("google.genai.Client", return_value=mock_client):
                result = generate_narrative(
                    persona="Executive",
                    anomaly_info={"churn_rate": 60.0, "annual_revenue_at_risk": 2940.0},
                    segment_info={"highest_segment": "Month-to-month", "highest_rate": 100.0, "lowest_segment": "Two year", "lowest_rate": 0.0},
                    auc=0.852,
                    recall=0.750,
                    selected_dimension="Contract"
                )
                self.assertEqual(result["insight_title"], "Critical Churn Alert for Executives")
                self.assertIn("Month-to-month", result["insight_body"])
                self.assertEqual(result["source"], "Gemini API (gemini-3.6-flash)")

    def test_gemini_narrative_error_handling(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "fake_test_key"}):
            with patch("google.genai.Client", side_effect=Exception("Authentication error")):
                result = generate_narrative(
                    persona="Executive",
                    anomaly_info={"churn_rate": 60.0, "annual_revenue_at_risk": 2940.0},
                    segment_info={"highest_segment": "Month-to-month", "highest_rate": 100.0, "lowest_segment": "Two year", "lowest_rate": 0.0},
                    auc=0.852,
                    recall=0.750,
                    selected_dimension="Contract"
                )
                self.assertEqual(result["insight_title"], "Gemini Narrative Generation Failed")
                self.assertIn("Authentication error", result["insight_body"])
                self.assertEqual(result["source"], "Gemini API (Error)")
                self.assertIn("error", result)

    def test_html_report_export(self):
        report_html = generate_html_report(
            persona="Executive",
            anomaly_info={"total_customers": 5, "churn_rate": 60.0, "annual_revenue_at_risk": 2940.0},
            segment_info={"highest_segment": "Month-to-month", "highest_rate": 100.0, "lowest_segment": "Two year", "lowest_rate": 0.0},
            narrative={"insight_title": "Test Title", "insight_body": "Test Body"},
            confidence={"confidence_pct": 88, "label": "High Confidence", "explanation": "Strong signal"},
            actions=["Action 1", "Action 2"],
            evidence_items=[{"badge": "📌 Risk", "text": "High risk detected"}],
            auc=0.852,
            recall=0.750,
            top_feature="Contract: Month-to-month"
        )
        self.assertIn("<!DOCTYPE html>", report_html)
        self.assertIn("WhyGraph Executive Report", report_html)
        self.assertIn("Test Title", report_html)
        self.assertIn("Contract: Month-to-month", report_html)


    def test_real_dataset_pipeline(self):
        # Verify that actual Telco dataset loads and processes without errors
        data_path = os.path.join(PROJECT_ROOT, "data", "Telco-Customer-Churn.csv")
        self.assertTrue(os.path.exists(data_path), "Dataset file not found")
        
        df = pd.read_csv(data_path)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df = df.dropna().copy()
        df["Churn_Flag"] = df["Churn"].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0}).astype(int)
        
        anomaly_res = detect_kpi_anomalies(df)
        self.assertGreater(anomaly_res["total_customers"], 7000)
        self.assertGreater(anomaly_res["annual_revenue_at_risk"], 1000000)

        seg_res = analyze_segment_churn(df, "Contract")
        self.assertEqual(seg_res["highest_segment"], "Month-to-month")
        
        from engine.explainability import (
            build_shap_explainer,
            global_shap_importance,
            explain_single_customer,
            encode_customer_row
        )
        from xgboost import XGBClassifier

        X = df.drop(columns=["Churn", "Churn_Flag", "customerID"], errors="ignore")
        X = pd.get_dummies(X, drop_first=True).replace([np.inf, -np.inf], np.nan).fillna(0)
        y = df["Churn_Flag"]

        model = XGBClassifier(n_estimators=10, max_depth=3, random_state=42)
        model.fit(X, y)

        explainer = build_shap_explainer(model)
        shap_df = global_shap_importance(explainer, X, sample_size=100)
        self.assertGreater(len(shap_df), 0)

        # What-If single customer encoding test
        test_profile = {
            "Contract": "Month-to-month",
            "tenure": 3,
            "InternetService": "Fiber optic",
            "MonthlyCharges": 95.0,
            "TotalCharges": 285.0
        }
        encoded_row = encode_customer_row(test_profile, X.columns)
        single_expl = explain_single_customer(explainer, model, encoded_row)
        self.assertIn("probability", single_expl)
        self.assertGreater(single_expl["probability"], 0.0)


if __name__ == "__main__":
    unittest.main()
