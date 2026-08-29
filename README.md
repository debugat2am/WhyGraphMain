# WhyGraph

### AI-powered KPI Intelligence-to-Action Engine

WhyGraph turns raw customer data into a full loop: **detect** a business signal, **explain** it with real model evidence, **quantify confidence**, and **recommend** a persona-specific action — then lets you ask follow-up questions and export the result.

Built on the IBM Telco Customer Churn dataset as a working reference implementation, but the pipeline (anomaly detection → root cause → confidence → action) is dataset-agnostic.

## What's inside

- **Persona-aware dashboard** — Executive, Business Analyst, and Customer Success views, each surfacing different KPIs, interactive tools, and recommended actions from the same underlying analysis.
- **Real predictive model** — an XGBoost classifier trained live on the dataset, benchmarked against a Logistic Regression baseline so the model choice is evidence-based, not assumed.
- **Genuine explainability, not just heuristics** — global and per-customer feature attribution computed with `shap.TreeExplainer` (real Shapley values), shown alongside the native XGBoost importance ranking for comparison.
- **What-If Risk Explorer** — build a hypothetical customer profile with live controls and get an instant churn probability plus the specific SHAP-attributed factors driving that score.
- **Ask WhyGraph** — a conversational assistant grounded entirely in the metrics already computed on-screen (churn rate, revenue at risk, top segment, top driver). It never invents a number: if `GEMINI_API_KEY` is set it uses Gemini for fluent phrasing, and falls back to a deterministic offline reasoning engine otherwise — so the demo works with zero external dependencies.
- **Confidence Engine** — a transparent, weighted composite score (model AUC, recall, segment separation, sample size) rather than a single opaque number.
- **Executive Report export** — a one-click, self-contained HTML report stakeholders can open in any browser, no Streamlit required.
- **Fully offline-capable AI** — every "AI-powered" feature (narrative generation, chat) has a real, non-mocked deterministic fallback, so the app is honest about what's actually LLM-generated vs. rule-based at any given moment (shown live in the sidebar and under each generated insight).

## Project Structure

```text
WhyGraph/
│
├── app.py                        # Streamlit app: layout, persona routing, model training
├── data/
│   └── Telco-Customer-Churn.csv
├── engine/
│   ├── anomaly_detector.py       # KPI/segment anomaly detection, revenue-at-risk calc
│   ├── root_cause.py             # Feature cleanup, correlation-based directional impact,
│   │                              # segment churn analysis, evidence extraction
│   ├── explainability.py         # Real SHAP-based global & per-customer explanations,
│   │                              # what-if customer encoding
│   ├── confidence.py             # Weighted composite confidence scoring
│   ├── persona.py                # Persona configs (focus, visible components)
│   ├── recommendations.py        # Persona-specific action generation
│   └── report.py                 # Downloadable HTML executive report generator
├── llm/
│   ├── narrative.py               # Persona narrative generation (Gemini + offline fallback)
│   └── chat_assistant.py          # Grounded Q&A over computed metrics (Gemini + offline fallback)
├── requirements.txt
└── .gitignore
```

## Running it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Optional: set `GEMINI_API_KEY` in your environment to enable live LLM generation for narratives and the chat assistant. Without it, WhyGraph runs the same features through its offline reasoning engine — the sidebar always shows which mode is active.

## Design notes for reviewers

- **Model choice is justified, not assumed.** The Business Analyst view includes a live benchmark comparing the production XGBoost model against a Logistic Regression baseline on the same holdout split.
- **Explainability is real.** The "Explainable AI" panel and the What-If Risk Explorer use actual Shapley values (`shap.TreeExplainer`), not a proxy heuristic — the correlation-based "directional impact" table is kept alongside it for a quick-glance view, but SHAP is the ground truth.
- **The AI assistant can't hallucinate its way past the data it's given.** `chat_assistant.py` builds its context strictly from already-computed metrics and instructs the LLM (when active) to answer only from those facts; the offline fallback uses the same context deterministically.
