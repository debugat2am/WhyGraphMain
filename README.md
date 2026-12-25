# WhyGraph

### AI-powered KPI Intelligence-to-Action Engine

WhyGraph turns raw customer data into a full loop: **detect** a business signal, **explain** it with real model evidence, **quantify confidence**, and **recommend** a persona-specific action — then lets you ask follow-up questions and export the result.

Built on the IBM Telco Customer Churn dataset as a working reference implementation, but the pipeline (anomaly detection → root cause → confidence → action) is dataset-agnostic.

## What's inside

- **Persona-aware dashboard** — Executive, Business Analyst, and Customer Success views, each surfacing different KPIs, interactive tools, and recommended actions from the same underlying analysis.
- **Real predictive model** — an XGBoost classifier trained live on the dataset, with an adjustable decision threshold. It is benchmarked against Logistic Regression with 5-fold cross-validation; on this dataset the two are effectively tied (ROC-AUC ≈ 0.85).
- **Genuine explainability, not just heuristics** — global and per-customer feature attribution computed with `shap.TreeExplainer` (real Shapley values), shown alongside the native XGBoost importance ranking for comparison.
- **What-If Risk Explorer** — build a hypothetical customer profile with live controls and get an instant churn probability plus the specific SHAP-attributed factors driving that score.
- **Ask WhyGraph** — a conversational assistant grounded entirely in the metrics already computed on-screen (churn rate, revenue at risk, top segment, top driver). It never invents a number: powered by Google Gemini for fluent, accurate analysis strictly based on dashboard data.
- **Honest risk scoring** — the at-risk watchlist and revenue at risk cover active customers only, scored out-of-fold (by models that never saw them in training). Revenue already lost to churn is reported separately.
- **Confidence Engine** — a transparent, weighted composite score (model AUC above chance, recall, segment separation, sample size) rather than a single opaque number.
- **Executive Report export** — a one-click, self-contained HTML report stakeholders can open in any browser, no Streamlit required.
- **Gemini-Powered Predictive Intelligence** — AI-powered narrative generation and conversational assistant powered by Google Gemini (configured via the sidebar with your Gemini API key and model selector).

## Project Structure

```text
WhyGraph/
│
├── app.py                        # Streamlit app: layout, persona routing, model training
├── data/
│   └── Telco-Customer-Churn.csv
├── engine/
│   ├── anomaly_detector.py       # KPI/segment anomaly detection, revenue lost / at risk
│   ├── root_cause.py             # Feature cleanup, correlation-based directional impact,
│   │                              # segment churn analysis, evidence extraction
│   ├── explainability.py         # Real SHAP-based global & per-customer explanations,
│   │                              # what-if customer encoding
│   ├── scoring.py                # Models, cross-validation, threshold metrics, watchlist,
│   │                              # contract conversion simulator
│   ├── confidence.py             # Weighted composite confidence scoring
│   ├── persona.py                # Persona configs (focus, visible components)
│   ├── recommendations.py        # Persona-specific action generation
│   └── report.py                 # Downloadable HTML executive report generator
├── llm/
│   ├── narrative.py               # Persona narrative generation (Google Gemini)
│   └── chat_assistant.py          # Grounded Q&A over computed metrics (Google Gemini)
├── requirements.txt
└── .gitignore
```

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Set `GEMINI_API_KEY` in your environment or enter it directly in the Streamlit sidebar to enable AI narratives and the conversational assistant.

## Design notes for reviewers

- **The model comparison is reported as it is.** The Business Analyst view compares XGBoost with Logistic Regression using 5-fold cross-validation, and says so when they are effectively tied.
- **The contract simulator is a scenario, not a forecast.** It uses the model's contract effect with other attributes held fixed, scaled by an adjustable assumption about how much of that effect is causal.
- **Explainability is real.** The "Explainable AI" panel and the What-If Risk Explorer use actual Shapley values (`shap.TreeExplainer`), not a proxy heuristic — the correlation-based "directional impact" table is kept alongside it for a quick-glance view, but SHAP is the ground truth.
- **The AI assistant can't hallucinate its way past the data it's given.** `chat_assistant.py` builds its context strictly from already-computed metrics and instructs Gemini to answer only from those facts.
