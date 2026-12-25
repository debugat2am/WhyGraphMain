# WhyGraph

### AI-powered KPI Intelligence-to-Action Engine

**[Live demo](https://whygraphmain-hzgqswhi7wf9rkigujulbn.streamlit.app)**

[![Tests](https://github.com/debugat2am/WhyGraphMain/actions/workflows/tests.yml/badge.svg)](https://github.com/debugat2am/WhyGraphMain/actions/workflows/tests.yml)

WhyGraph turns raw customer data into a full loop: **detect** a business signal, **explain** it with real model evidence, **score** the evidence, and **recommend** a persona-specific action — then lets you ask questions and download a report.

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

### Why the default threshold is 30%

The app flags customers with a churn probability of 30% or more, rather than the usual 50%. On the 1,407 holdout customers, 374 of whom left:

| Threshold | Churners caught | Churners missed | False alarms |
|---|---|---|---|
| **30% (default)** | 288 (77%) | 86 | 273 |
| 50% | 201 (54%) | 173 | 117 |

Losing a customer usually costs more than an unneeded call, so catching 87 more churners is treated as worth 156 more false alarms. That is a judgement, not a measured cost: if outreach is expensive, raise the threshold in Settings. The Evidence score always uses recall at 50%, so moving the threshold doesn't change it.

| Test a customer | At-risk customers |
|---|---|
| ![Test a customer](docs/screenshots/what-if.png) | ![At-risk customers](docs/screenshots/watchlist.png) |

![Why customers leave](docs/screenshots/shap.png)

## What's inside

- **The why graph** — overall churn branching to the worst-hit group in each category, with branch thickness showing how many customers were lost.
- **Persona-aware dashboard** — Executive, Business Analyst, and Customer Success views, each with its own KPIs, next steps, and tool (contract simulator, model check, at-risk customer list). Light and dark themes.
- **Real predictive model** — an XGBoost classifier, trained by `train.py` and loaded by the app, with an adjustable decision threshold. It is benchmarked against Logistic Regression with 5-fold cross-validation; on this dataset the two are effectively tied (ROC-AUC ≈ 0.85).
- **What drives the model's predictions** — the top features ranked by SHAP value (`shap.TreeExplainer`), colored by whether they raise or lower risk. The Business Analyst view can compare this with XGBoost's built-in importance.
- **Test a customer** — describe a customer and see their churn probability, plus what pushes it up or down.
- **Ask** — a Gemini assistant that is given the metrics computed on-screen (churn rate, revenue at risk, top segment, top driver) and told to answer only from them. Like any LLM it can still make mistakes, so check key figures.
- **At-risk customers** — a ranked list with a suggested action for each customer, based on their contract, tenure, tech support, online security and payment method. The actions are rule-based ideas, not offers proven to reduce churn.
- **Honest risk scoring** — the at-risk list and revenue at risk cover active customers only, scored out-of-fold (by models that never saw them in training). Revenue already lost to churn is reported separately.
- **Evidence score** — how far to trust the findings, out of 100: model skill above chance (60%), recall (20%), the gap between groups (15%) and sample size (5%). It is a rule of thumb, not a probability.
- **Downloadable report** — a one-page HTML summary of the current view that opens in any browser.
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
│   ├── root_cause.py             # Segment churn analysis, evidence, suggested actions
│   ├── explainability.py         # SHAP global and per-customer explanations
│   ├── confidence.py             # Evidence score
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
- **Explanations come from the model itself.** "What drives the model's predictions" and "Test a customer" both use SHAP values. They show what the model relies on, not what causes churn.
- **The AI assistant is constrained, not guaranteed.** `chat_assistant.py` sends Gemini only already-computed metrics and tells it to answer from those facts. That reduces invented numbers but can't rule them out.

## License

[MIT](LICENSE)
