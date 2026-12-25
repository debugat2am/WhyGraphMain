"""Runs the full Streamlit app headlessly for every persona (no Gemini calls)."""
import os
import unittest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestAppSmoke(unittest.TestCase):

    def setUp(self):
        # An existing (even empty) variable wins over .env, so no real key is used.
        self._env = dict(os.environ)
        self._cwd = os.getcwd()
        os.environ["GEMINI_API_KEY"] = ""
        os.chdir(PROJECT_ROOT)

    def tearDown(self):
        os.chdir(self._cwd)
        os.environ.clear()
        os.environ.update(self._env)

    def test_all_personas_and_threshold(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(os.path.join(PROJECT_ROOT, "app.py"), default_timeout=120).run()
        self.assertFalse(at.exception)
        metrics = {m.label: m.value for m in at.metric}
        self.assertEqual(metrics["Annual Revenue Lost"], "$1,669,570")
        self.assertNotEqual(metrics["Annual Revenue at Risk"], metrics["Annual Revenue Lost"])
        recall_before = float(metrics["Recall (Sensitivity)"])

        at.sidebar.slider(key="decision_threshold").set_value(0.30).run()
        self.assertFalse(at.exception)
        metrics = {m.label: m.value for m in at.metric}
        self.assertGreater(float(metrics["Recall (Sensitivity)"]), recall_before + 0.15)

        for persona in ["Business Analyst", "Customer Success"]:
            at.sidebar.selectbox[0].set_value(persona).run()
            self.assertFalse(at.exception, persona)

        watchlist = next(d.value for d in at.dataframe if "customerID" in d.value.columns)
        import pandas as pd
        raw = pd.read_csv("data/Telco-Customer-Churn.csv").set_index("customerID")
        self.assertGreater(len(watchlist), 0)
        self.assertTrue((raw.loc[watchlist["customerID"], "Churn"] == "No").all())


if __name__ == "__main__":
    unittest.main()
