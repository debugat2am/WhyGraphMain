"""Chart builders. Each takes computed values and the active palette, and does no analysis."""
import html

import plotly.graph_objects as go


def _style(fig: go.Figure, palette: dict, height: int) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=0, r=48, t=8, b=56),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="IBM Plex Sans, sans-serif", size=14, color=palette["ink"]),
        showlegend=False,
        bargap=0.42,
        barcornerradius=4,
        dragmode=False
    )
    fig.update_xaxes(gridcolor=palette["line"], zeroline=False, title_font=dict(color=palette["muted"], size=13), title_standoff=12,
                     tickfont_color=palette["muted"])
    fig.update_yaxes(showgrid=False, automargin=True, ticksuffix="  ")
    return fig


def segment_bars(labels, rates, customers, average: float, palette: dict) -> go.Figure:
    """Churn rate per group, highest on top, with the overall rate as a reference line."""
    fig = go.Figure(go.Bar(
        x=list(rates), y=list(labels), orientation="h",
        marker_color=[palette["risk"] if r > average else palette["safe"] for r in rates],
        text=[f"{r:.1f}%" for r in rates], textposition="outside", cliponaxis=False,
        customdata=list(customers),
        hovertemplate="%{y}<br>%{x:.1f}% churned, of %{customdata:,} customers<extra></extra>"
    ))
    _style(fig, palette, 90 + 52 * len(labels))
    fig.update_layout(margin_t=30)
    fig.update_yaxes(autorange="reversed", type="category")
    fig.update_xaxes(range=[0, max(max(rates), average) * 1.15], ticksuffix="%")
    fig.add_vline(x=average, line=dict(color=palette["muted"], width=1.5, dash="dot"),
                  annotation=dict(text=f"All customers {average:.1f}%", font_color=palette["muted"], yanchor="bottom", y=1),
                  annotation_position="top")
    return fig


def driver_bars(names, strengths, directions, palette: dict) -> go.Figure:
    """Global SHAP strength per feature, colored by direction."""
    colors = {"raises": palette["risk"], "lowers": palette["safe"], "mixed": palette["neutral"]}
    words = {"raises": "raises risk", "lowers": "lowers risk", "mixed": "no clear direction"}
    fig = go.Figure()
    for key in ("raises", "lowers", "mixed"):
        rows = [(n, s) for n, s, d in zip(names, strengths, directions) if d == key]
        if rows:
            fig.add_bar(
                x=[s for _, s in rows], y=[n for n, _ in rows], orientation="h",
                name=words[key].capitalize(), marker_color=colors[key],
                hovertemplate="%{y}<br>" + words[key] + ", strength %{x:.2f}<extra></extra>"
            )
    _style(fig, palette, 440)
    fig.update_layout(showlegend=True, barmode="overlay", margin_t=36,
                      legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"))
    fig.update_yaxes(categoryorder="array", categoryarray=list(names)[::-1])
    fig.update_xaxes(title="Average effect on predicted risk (|SHAP|, log-odds)")
    return fig


def contribution_bars(names, values, palette: dict) -> go.Figure:
    """One customer's SHAP contributions, pushing risk down (left) or up (right)."""
    fig = go.Figure(go.Bar(
        x=list(values), y=list(names), orientation="h",
        marker_color=[palette["risk"] if v > 0 else palette["safe"] for v in values],
        text=[f"{v:+.2f}" for v in values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}<br>%{x:+.3f} log-odds<extra></extra>"
    ))
    _style(fig, palette, 370)
    reach = max(abs(v) for v in values) * 1.3
    low = -reach if min(values) < 0 else 0
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[low, reach], title="Effect on risk (SHAP, log-odds)")
    fig.add_vline(x=0, line=dict(color=palette["muted"], width=1))
    return fig


def _why_graph_svg(anomaly: dict, branches: list, compact: bool) -> str:
    """One drawing of the graph. compact is a narrower layout for phones."""
    width, start, dot = (470, 128, 196) if compact else (900, 262, 540)
    big, note, rate, name = (38, 13, 21, 16) if compact else (68, 16, 26, 18)
    rate_x, name_x = (dot + 14, dot + 92) if compact else (dot + 18, dot + 112)

    row, top = 74, 38
    height = top * 2 + row * (len(branches) - 1)
    middle, bend = height / 2, (start + dot) / 2
    most = max(b["churned"] for b in branches)
    overall = anomaly["churn_rate"]

    parts = []
    for i, b in enumerate(branches):
        y = top + i * row
        thickness = 3 + 17 * b["churned"] / most
        counts = f'{b["churned"]:,} of {b["customers"]:,} left'
        if not compact:
            counts += f', {b["churn_rate"] / overall:.1f}× average'
        parts.append(
            f'<path d="M{start} {middle} C {bend} {middle}, {bend} {y}, {dot} {y}" fill="none" '
            f'stroke="var(--wg-risk)" stroke-opacity=".34" stroke-width="{thickness:.1f}"/>'
            f'<circle cx="{dot}" cy="{y}" r="6" fill="var(--wg-risk)" stroke="var(--wg-surface)" stroke-width="2"/>'
            f'<text x="{rate_x}" y="{y + 9}" font-size="{rate}" font-weight="600" fill="var(--wg-ink)">{b["churn_rate"]:.1f}%</text>'
            f'<text x="{name_x}" y="{y - 3}" font-size="{name}" font-weight="600" fill="var(--wg-ink)">{html.escape(b["segment"])}</text>'
            f'<text x="{name_x}" y="{y + 18}" font-size="13" fill="var(--wg-muted)">{counts}</text>'
        )
    parts.append(
        f'<text x="0" y="{middle + 8}" font-size="{big}" font-weight="700" fill="var(--wg-ink)" '
        f'font-family="Bricolage Grotesque, sans-serif" letter-spacing="-1.5">{overall:.1f}%</text>'
        f'<text x="2" y="{middle + 34}" font-size="{note}" fill="var(--wg-muted)">of customers left</text>'
        f'<text x="2" y="{middle + 54}" font-size="13" fill="var(--wg-muted)">'
        f'{anomaly["churned_customers"]:,} of {anomaly["total_customers"]:,}</text>'
    )
    groups = "; ".join(f"{b['segment']} {b['churn_rate']:.1f}%" for b in branches)
    return (
        f'<svg class="{"wg-compact" if compact else "wg-wide"}" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="Overall churn {overall:.1f}%. Highest-churn groups: {html.escape(groups)}">'
        + "".join(parts) + "</svg>"
    )


def why_graph(anomaly: dict, branches: list) -> str:
    """
    The why graph: overall churn on the left, branching to the worst-hit group in
    each dimension. Branch thickness is the number of customers lost in that group.
    CSS shows the wide or the compact drawing, depending on the space available.
    """
    if not branches:
        return ""
    drawings = "".join(_why_graph_svg(anomaly, branches, compact) for compact in (False, True))
    return f'<div class="wg-graph">{drawings}</div>'
