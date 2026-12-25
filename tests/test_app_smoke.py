"""Runs the full Streamlit app headlessly (Gemini is always mocked or disabled)."""
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from streamlit.testing.v1 import AppTest

from engine.data import load_customers
from engine.explainability import encode_customer_row
from engine.report import generate_html_report
from engine.root_cause import DIMENSION_LABELS, ROUTINE_ACTION

APP = os.path.join(PROJECT_ROOT, "app.py")
GEMINI_RESULT = {
    "insight_title": "AI title <script>alert(1)</script>",
    "insight_body": "Body with **bold** and <img src=x onerror=alert(1)>",
    "summary_text": "AI summary",
    "source": "Gemini API (test)",
}


class TestApp(unittest.TestCase):

    def setUp(self):
        # An existing (even empty) variable wins over .env, so no real key is used.
        env = patch.dict(os.environ, {"GEMINI_API_KEY": "", "GEMINI_MODEL": "gemini-3.5-flash"})
        env.start()
        self.addCleanup(env.stop)

    def run_app(self):
        at = AppTest.from_file(APP, default_timeout=120).run()
        self.assertFalse(at.exception)
        return at

    @staticmethod
    def metrics(at):
        return {m.label: m.value for m in at.metric}

    def test_all_personas_and_threshold(self):
        at = self.run_app()
        metrics = self.metrics(at)
        self.assertEqual(metrics["Annual Revenue Lost"], "$1,669,570")
        self.assertNotEqual(metrics["Annual Revenue at Risk"], metrics["Annual Revenue Lost"])
        self.assertEqual(at.sidebar.slider(key="decision_threshold").value, 0.30)
        self.assertEqual(metrics["Recall (Sensitivity)"], "0.770")

        at.sidebar.slider(key="decision_threshold").set_value(0.50).run()
        self.assertFalse(at.exception)
        at_half = self.metrics(at)
        self.assertEqual(at_half["Recall (Sensitivity)"], "0.537")
        # Flagging more customers must not make the evidence look stronger.
        self.assertEqual(at_half["Evidence score"], metrics["Evidence score"])
        at.sidebar.slider(key="decision_threshold").set_value(0.30).run()

        for persona in ["Business Analyst", "Customer Success"]:
            at.segmented_control(key="persona").set_value(persona).run()
            self.assertFalse(at.exception, persona)

        watchlist = next(d.value for d in at.dataframe if "customerID" in d.value.columns)
        churned = load_customers().set_index("customerID")["Churn_Flag"]
        self.assertGreater(len(watchlist), 0)
        self.assertEqual(churned.loc[watchlist["customerID"]].sum(), 0)
        self.assertNotIn(ROUTINE_ACTION, set(watchlist["Recommended_Intervention"]))

    def test_runs_from_another_folder(self):
        cwd = os.getcwd()
        self.addCleanup(os.chdir, cwd)
        os.chdir(tempfile.gettempdir())
        self.run_app()

    def test_every_category_updates_the_headline_in_plain_words(self):
        at = self.run_app()
        for dimension in DIMENSION_LABELS:
            at.selectbox(key="segment").set_value(dimension).run()
            self.assertFalse(at.exception, dimension)
            headline = next(m.value for m in at.markdown if "wg-finding" in m.value)
            self.assertNotIn(" group", headline)  # the fallback wording, used when a phrase is missing

    def test_no_internet_customer_cannot_have_internet_add_ons(self):
        at = self.run_app()
        with patch("engine.explainability.encode_customer_row", wraps=encode_customer_row) as encode:
            next(b for b in at.main.selectbox if b.label == "Internet service").set_value("No").run()
        self.assertFalse(at.exception)
        profile = encode.call_args.args[0]
        for column in ("TechSupport", "OnlineSecurity", "OnlineBackup", "StreamingTV"):
            self.assertEqual(profile[column], "No internet service")

    def test_chat_is_off_without_a_key_and_failed_answers_are_not_saved(self):
        at = self.run_app()
        self.assertTrue(at.chat_input[0].disabled)

        os.environ["GEMINI_API_KEY"] = "fake"
        at = self.run_app()
        with patch("llm.chat_assistant.answer_question", return_value={"answer": "x", "source": "", "error": "quota"}):
            next(b for b in at.button if b.label == "Why is churn high?").click().run()
        self.assertFalse(at.exception)
        self.assertIn("quota", at.error[0].value)
        self.assertEqual(len(at.chat_message), 0)

    def test_works_without_api_key(self):
        with patch("engine.report.generate_html_report", wraps=generate_html_report) as report:
            at = self.run_app()
        self.assertEqual(report.call_args.kwargs["narrative"]["source"], "WhyGraph rules (no AI)")
        self.assertNotIn("Gemini API Key Required", " ".join(m.value for m in at.markdown))

    def test_gemini_is_called_only_on_request_and_output_is_escaped(self):
        os.environ["GEMINI_API_KEY"] = "fake"
        with patch("llm.narrative.generate_narrative", return_value=GEMINI_RESULT) as gemini:
            at = self.run_app()
            for value in (0.4, 0.3, 0.5):
                at.sidebar.slider(key="decision_threshold").set_value(value).run()
            gemini.assert_not_called()

            next(b for b in at.button if "Gemini" in b.label).click().run()
            self.assertFalse(at.exception)
            self.assertEqual(gemini.call_count, 1)

            # The result survives reruns, and returning to the same view reuses it.
            at.sidebar.slider(key="decision_threshold").set_value(0.4).run()
            at.sidebar.slider(key="decision_threshold").set_value(0.5).run()
            self.assertEqual(gemini.call_count, 1)

        page = " ".join(m.value for m in at.markdown)
        self.assertIn("AI title &lt;script&gt;", page)
        self.assertIn("<b>bold</b>", page)
        self.assertNotIn("<script", page)
        self.assertNotIn("<img", page)

    def test_model_choice_does_not_leak_between_sessions(self):
        first, second = self.run_app(), None
        box = next(b for b in first.sidebar.selectbox if b.label == "Gemini Model")
        self.assertEqual(box.value, "gemini-3.5-flash")
        box.set_value("gemini-3.6-flash").run()
        self.assertEqual(os.environ["GEMINI_MODEL"], "gemini-3.5-flash")
        second = self.run_app()
        self.assertEqual(
            next(b for b in second.sidebar.selectbox if b.label == "Gemini Model").value, "gemini-3.5-flash"
        )


if __name__ == "__main__":
    unittest.main()
