# WhyGraph

### AI-powered KPI Intelligence-to-Action Engine

[![Tests](https://github.com/debugat2am/WhyGraphMain/actions/workflows/tests.yml/badge.svg)](https://github.com/debugat2am/WhyGraphMain/actions/workflows/tests.yml)

WhyGraph turns raw customer data into a full loop: **detect** a business signal, **explain** it with real model evidence, **quantify confidence**, and **recommend** a persona-specific action — then lets you ask follow-up questions and export the result.

Built on the IBM Telco Customer Churn dataset. Column names are specific to that dataset, so using other data would need code changes.

![Executive view](docs/screenshots/executive.png)

## Results

7,032 customers, 26.6% churned. `python train.py` reproduces these numbers.

| | XGBoost | Logistic Regression |
|---|---|---|
| ROC-AUC (5-fold cross-validation) | 0.848 | 0.845 |
| Recall / precision at 50% threshold (holdout) | 0.537 / 0.632 | 0.575 / 0.648 |
| Recall / precision at 30% threshold (holdout) | 0.770 / 0.513 | 0.759 / 0.512 |

The two models are effectively tied. Annual revenue already lost to churn is **$1,669,570**; annual revenue at risk among active customers (charges × churn probability) is about **$801,000**.

| What-If Risk Explorer | At-risk watchlist |
|---|---|
| ![What-If Risk Explorer](docs/screenshots/what-if.png) | ![At-risk watchlist](docs/screenshots/watchlist.png) |

![Why customers leave](docs/screenshots/shap.png)

## What's inside

- **The why graph** — overall churn branching to the worst-hit group in each category, with branch thickness showing how many customers were lost.
- **Persona-aware dashboard** — Executive, Business Analyst, and Customer Success views, each with its own KPIs, next steps, and tool (contract simulator, model check, at-risk customer list). Light and dark themes.
- **Real predictive model** — an XGBoost classifier, trained by `train.py` and loaded by the app, with an adjustable decision threshold. It is benchmarked against Logistic Regression with 5-fold cross-validation; on this dataset the two are effectively tied (ROC-AUC ≈ 0.85).
- **Genuine explainability, not just heuristics** — global and per-customer feature attribution computed with `shap.TreeExplainer` (real Shapley values), shown alongside the native XGBoost importance ranking for comparison.
- **What-If Risk Explorer** — build a hypothetical customer profile with live controls and get an instant churn probability plus the specific SHAP-attributed factors driving that score.
- **Ask WhyGraph** — a Gemini assistant that is given the metrics computed on-screen (churn rate, revenue at risk, top segment, top driver) and told to answer only from them. Like any LLM it can still make mistakes, so check key figures.
- **Honest risk scoring** — the at-risk watchlist and revenue at risk cover active customers only, scored out-of-fold (by models that never saw them in training). Revenue already lost to churn is reported separately.
- **Confidence Engine** — a transparent, weighted composite score (model AUC above chance, recall, segment separation, sample size) rather than a single opaque number.
- **Executive Report export** — a one-click, self-contained HTML report stakeholders can open in any browser, no Streamlit required.
- **Works without AI** — insights are written from templates and the computed metrics by default. With a Gemini key, a button generates an AI version on request.

## Project Structure

```text
WhyGraph/
├── app.py                        # Streamlit app: layout and persona views
├── train.py                      # Trains the model and saves it to models/
├── data/
│   └── Telco-Customer-Churn.csv
├── models/                       # Saved model, per-customer scores and metrics
├── ui/
│   ├── theme.py                  # Colors and CSS
│   └── charts.py                 # Why graph and Plotly charts
├── .streamlit/config.toml        # Light and dark themes, fonts
├── static/                       # Bundled fonts (SIL Open Font License)
├── engine/
│   ├── data.py                   # Dataset loading and cleaning
│   ├── scoring.py                # Models, cross-validation, threshold metrics, watchlist,
│   │                             # contract conversion simulator
│   ├── artifacts.py              # Saving and loading the trained model
│   ├── anomaly_detector.py       # KPI/segment anomalies, revenue lost / at risk
│   ├── root_cause.py             # Segment churn analysis, evidence, interventions
│   ├── explainability.py         # SHAP global and per-customer explanations
│   ├── confidence.py             # Weighted composite confidence scoring
│   ├── formatting.py             # Escapes AI output before display
│   ├── recommendations.py        # Persona-specific actions
│   └── report.py                 # Downloadable HTML report
├── llm/
│   ├── narrative.py              # Rule-based narrative, optional Gemini version
│   └── chat_assistant.py         # Q&A over the computed metrics (Gemini)
└── tests/
```

## Running it

Requires Python 3.12 or newer (developed and tested on 3.13).

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard works without an API key. To enable Gemini narratives and the chat assistant, set `GEMINI_API_KEY` in your environment or paste a key into the sidebar.

The trained model is included. Retrain it after changing the dataset or model settings:

```bash
python train.py
```

Run the tests:

```bash
python -m unittest discover -s tests
```

## Design notes for reviewers

- **The model comparison is reported as it is.** The Business Analyst view compares XGBoost with Logistic Regression using 5-fold cross-validation, and says so when they are effectively tied.
- **The contract simulator is a scenario, not a forecast.** It uses the model's contract effect with other attributes held fixed, scaled by an adjustable assumption about how much of that effect is causal.
- **Explainability is real.** The "Explainable AI" panel and the What-If Risk Explorer use actual Shapley values (`shap.TreeExplainer`), not a proxy heuristic — the correlation-based "directional impact" table is kept alongside it for a quick-glance view, but SHAP is the ground truth.
- **The AI assistant is constrained, not guaranteed.** `chat_assistant.py` sends Gemini only already-computed metrics and tells it to answer from those facts. That reduces invented numbers but can't rule them out.

## License

[MIT](LICENSE)
