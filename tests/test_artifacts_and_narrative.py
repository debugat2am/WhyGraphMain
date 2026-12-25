"""Checks the saved model matches a fresh training run, plus narrative and HTML safety."""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from engine.anomaly_detector import detect_kpi_anomalies
from engine.artifacts import ArtifactError, load_artifacts
from engine.data import load_customers
from engine.formatting import to_safe_html, to_safe_markdown
from engine.report import generate_html_report
from engine.root_cause import analyze_segment_churn, derive_recommended_intervention
from engine.scoring import encode_features
from llm.narrative import rule_based_narrative


class TestArtifacts(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = load_customers()
        cls.saved = load_artifacts(cls.df)

    def test_retraining_reproduces_saved_metrics(self):
        from train import train
        with tempfile.TemporaryDirectory() as tmp:
            fresh = train(tmp)
        saved = self.saved["metrics"]
        self.assertEqual(fresh["annual_revenue_lost"], saved["annual_revenue_lost"])
        self.assertEqual(fresh["holdout_customers"], saved["holdout_customers"])
        # Small tolerances: XGBoost can differ slightly between platforms.
        for key in ("xgboost_cv_auc", "logreg_cv_auc", "xgboost_holdout_auc"):
            self.assertAlmostEqual(fresh[key], saved[key], delta=0.005, msg=key)
        self.assertAlmostEqual(fresh["annual_revenue_at_risk"], saved["annual_revenue_at_risk"], delta=15_000)

    def test_saved_model_matches_saved_scores(self):
        probs = self.saved["model"].predict_proba(encode_features(self.df))[:, 1]
        self.assertLess(abs(probs - self.saved["scores"]["xgb"].values).max(), 1e-4)

    def test_stale_or_missing_model_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(ArtifactError):
            load_artifacts(self.df, tmp)
        with patch("engine.artifacts.data_fingerprint", return_value="other"), self.assertRaises(ArtifactError):
            load_artifacts(self.df)

    def test_action_depends_on_each_customer_attribute(self):
        base = {
            "Contract": "Month-to-month", "tenure": 24, "TechSupport": "No", "OnlineSecurity": "No",
            "PaymentMethod": "Electronic check", "Churn_Probability": 80
        }
        action = derive_recommended_intervention(base)
        for change in (
            {"Contract": "One year"}, {"tenure": 2}, {"tenure": 8}, {"TechSupport": "Yes"},
            {"OnlineSecurity": "Yes"}, {"PaymentMethod": "Credit card (automatic)"}
        ):
            self.assertNotEqual(derive_recommended_intervention({**base, **change}), action, change)

    def test_no_internet_customers_are_never_offered_internet_add_ons(self):
        offline = self.df[self.df["InternetService"] == "No"]
        for probability in (5, 40, 60, 90):
            for action in offline.assign(Churn_Probability=probability).apply(derive_recommended_intervention, axis=1):
                self.assertNotRegex(action.lower(), "tech support|security")

    def test_high_risk_customers_get_varied_actions(self):
        flagged = self.df.assign(Churn_Probability=self.saved["scores"]["oof"].values * 100)
        flagged = flagged[(flagged["Churn_Flag"] == 0) & (flagged["Churn_Probability"] >= 70)]
        shares = flagged.apply(derive_recommended_intervention, axis=1).value_counts(normalize=True)
        self.assertGreaterEqual(len(shares), 5)
        self.assertLess(shares.iloc[0], 0.5)

    def test_rule_based_narrative_uses_computed_numbers(self):
        kpis = detect_kpi_anomalies(self.df, self.saved["scores"]["oof"])
        segment = analyze_segment_churn(self.df, "Contract")
        for persona in ("Executive", "Business Analyst", "Customer Success"):
            res = rule_based_narrative(persona, kpis, segment, 0.537, "Contract", 0.5)
            self.assertIn("42.7%", res["insight_title"])
            self.assertIn("2.8%", res["insight_title"])
        executive = rule_based_narrative("Executive", kpis, segment, 0.537, "Contract")
        self.assertIn("$1,669,570", executive["insight_body"])
        self.assertIn(f"${kpis['annual_revenue_at_risk']:,.0f}", executive["insight_body"])


class TestSafeFormatting(unittest.TestCase):

    def test_html_is_escaped_except_bold(self):
        self.assertEqual(
            to_safe_html("<script>x</script> **a** <b>b</b> <b onclick=x>c</b> $5"),
            "&lt;script&gt;x&lt;/script&gt; <b>a</b> <b>b</b> &lt;b onclick=x&gt;c&lt;/b&gt; &#36;5"
        )

    def test_dollar_signs_are_not_math(self):
        self.assertEqual(to_safe_markdown(r"$5 and \$6"), r"\$5 and \$6")

    def test_report_escapes_narrative(self):
        html = generate_html_report(
            persona="Executive", anomaly_info={}, segment_info={},
            narrative={"insight_title": "<script>", "insight_body": "<img src=x>"},
            confidence={}, actions=[], evidence_items=[], auc=0.8, recall=0.5
        )
        self.assertNotIn("<script>", html)
        self.assertNotIn("<img", html)


if __name__ == "__main__":
    unittest.main()
