from datetime import datetime

from engine.formatting import to_safe_html


def generate_html_report(
    persona: str,
    anomaly_info: dict,
    segment_info: dict,
    narrative: dict,
    confidence: dict,
    actions: list,
    evidence_items: list,
    auc: float,
    recall: float,
    top_feature: str = "N/A",
    threshold: float = 0.5
) -> str:
    """
    Builds a single self-contained HTML file summarizing the current
    WhyGraph analysis -- a shareable, stakeholder-ready takeaway that
    doesn't require Streamlit or Python to open.
    """
    generated_at = datetime.now().strftime("%B %d, %Y %H:%M")

    evidence_html = "".join(
        f'<div class="evidence"><span class="badge">{e.get("badge","")}</span>'
        f'<p>{e.get("text","")}</p></div>'
        for e in evidence_items[:4]
    )

    actions_html = "".join(
        f'<div class="action"><b>{i}.</b> {a}</div>'
        for i, a in enumerate(actions, 1)
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>WhyGraph Executive Report — {persona}</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif; background:#f9fafb; color:#111827; margin:0; padding:40px; }}
  .container {{ max-width: 820px; margin: 0 auto; background:#fff; border-radius:14px; padding:40px; box-shadow:0 2px 10px rgba(0,0,0,0.06); }}
  h1 {{ font-size:30px; margin-bottom:0; }}
  .meta {{ color:#6b7280; font-size:14px; margin-bottom:28px; }}
  h2 {{ font-size:19px; margin-top:32px; border-bottom:2px solid #e5e7eb; padding-bottom:6px; }}
  .kpis {{ display:flex; gap:16px; flex-wrap:wrap; margin-top:16px; }}
  .kpi {{ flex:1; min-width:150px; background:#f3f4f6; border-radius:10px; padding:14px 16px; }}
  .kpi .label {{ font-size:12px; color:#6b7280; text-transform:uppercase; }}
  .kpi .value {{ font-size:22px; font-weight:800; }}
  .insight {{ background:#f7f1ff; border-left:5px solid #8b00ff; border-radius:10px; padding:18px 22px; margin-top:14px; }}
  .evidence {{ background:#fff; border:1px solid #e5e7eb; border-left:4px solid #3b82f6; border-radius:8px; padding:12px 16px; margin-top:10px; }}
  .badge {{ display:inline-block; background:#e2e8f0; color:#334155; font-size:11px; font-weight:700; padding:2px 8px; border-radius:4px; }}
  .action {{ background:#eff6ff; border-left:5px solid #2563eb; border-radius:8px; padding:12px 16px; margin-top:10px; }}
  .confidence-bar-bg {{ background:#e5e7eb; border-radius:8px; height:12px; margin-top:8px; }}
  .confidence-bar-fill {{ background:#16a34a; height:12px; border-radius:8px; }}
  footer {{ margin-top:36px; font-size:12px; color:#9ca3af; text-align:center; }}
</style>
</head>
<body>
<div class="container">
  <h1>WhyGraph Executive Report</h1>
  <div class="meta">{persona} View &middot; Generated {generated_at}</div>

  <h2>Business Health</h2>
  <div class="kpis">
    <div class="kpi"><div class="label">Total Customers</div><div class="value">{anomaly_info.get('total_customers', 0):,}</div></div>
    <div class="kpi"><div class="label">Churn Rate</div><div class="value">{anomaly_info.get('churn_rate', 0):.2f}%</div></div>
    <div class="kpi"><div class="label">Annual Revenue Lost</div><div class="value">${anomaly_info.get('annual_revenue_lost', 0):,.0f}</div></div>
    <div class="kpi"><div class="label">Annual Revenue at Risk</div><div class="value">${anomaly_info.get('annual_revenue_at_risk', 0):,.0f}</div></div>
    <div class="kpi"><div class="label">Model ROC-AUC</div><div class="value">{auc:.3f}</div></div>
  </div>

  <p style="color:#6b7280; font-size:13px;">Revenue lost: charges of customers who already churned. Revenue at risk: active customers' charges &times; churn probability.</p>

  <h2>Key Insight</h2>
  <div class="insight"><b>{to_safe_html(narrative.get('insight_title',''))}</b><br><br>{to_safe_html(narrative.get('insight_body',''))}</div>
  <p style="color:#6b7280; font-size:13px;">Source: {to_safe_html(narrative.get('source',''))}</p>

  <h2>Supporting Evidence</h2>
  {evidence_html}

  <h2>Confidence</h2>
  <div>{confidence.get('confidence_pct', 0)}% &mdash; {confidence.get('label','')}</div>
  <div class="confidence-bar-bg"><div class="confidence-bar-fill" style="width:{confidence.get('confidence_pct', 0)}%;"></div></div>
  <p style="color:#6b7280; font-size:13px;">{confidence.get('explanation','')}</p>

  <h2>Recommended Actions</h2>
  {actions_html}

  <h2>Model Notes</h2>
  <p style="color:#374151; font-size:14px;">
    XGBoost classifier &middot; ROC-AUC {auc:.3f} &middot; Recall {recall:.3f} at a {threshold:.0%} decision threshold &middot;
    Top SHAP-ranked driver: <b>{top_feature}</b>
  </p>

  <footer>WhyGraph | Metric_Minds | AI-powered KPI Intelligence-to-Action Engine</footer>
</div>
</body>
</html>"""
    return html
