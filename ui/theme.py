"""Colors and CSS shared by the page and its charts. Base colors live in .streamlit/config.toml."""
import streamlit as st

# "risk" always means more churn and "safe" always means less, everywhere in the app.
PALETTES = {
    "light": {
        "risk": "#C2314F", "safe": "#00739C", "neutral": "#6B818B",
        "ink": "#15303D", "muted": "#4F6671", "line": "#CFDCE2", "surface": "#FFFFFF"
    },
    "dark": {
        "risk": "#EF6A83", "safe": "#3FA0D0", "neutral": "#8FA5AF",
        "ink": "#E6EFF3", "muted": "#A9BDC6", "line": "#34515E", "surface": "#0F2530"
    }
}

CSS = """
<style>
:root { %s }
.block-container { padding-top: 3.25rem; padding-bottom: 3rem; max-width: 1180px; }

.wg-wordmark { font-family: "Bricolage Grotesque", sans-serif; font-size: 1.5rem; font-weight: 750; line-height: 1.2; }
.wg-tagline { color: var(--wg-muted); font-size: .95rem; }

.wg-finding { margin: .5rem 0 .25rem; }
.wg-finding h2 { font-size: clamp(1.5rem, 3.2vw, 2.15rem); line-height: 1.18; max-width: 26em; padding: 0; text-wrap: balance; }
.wg-finding p { max-width: 68ch; margin: .75rem 0 0; font-size: 1.05rem; line-height: 1.55; }

.wg-graph { container-type: inline-size; }
.wg-graph svg { width: 100%%; height: auto; }
.wg-graph .wg-wide { display: block; }
.wg-graph .wg-compact { display: none; }
@container (max-width: 620px) {
  .wg-graph .wg-wide { display: none; }
  .wg-graph .wg-compact { display: block; }
}

.wg-steps { margin: 0; padding-left: 1.4rem; max-width: 68ch; }
.wg-steps li { padding: .4rem 0 .4rem .3rem; line-height: 1.5; }
.wg-steps li::marker { font-weight: 650; color: var(--wg-safe); }

.wg-facts { margin: 0; max-width: 72ch; }
.wg-facts div { display: grid; grid-template-columns: 9.5rem 1fr; gap: 1rem; padding: .6rem 0; border-top: 1px solid var(--wg-line); }
.wg-facts dt { color: var(--wg-muted); }
.wg-facts dd { margin: 0; }

.wg-score { font-family: "Bricolage Grotesque", sans-serif; font-size: 3.4rem; font-weight: 700; line-height: 1; margin-bottom: .5rem; }
.wg-high { color: var(--wg-risk); }
.wg-low { color: var(--wg-safe); }

.wg-matrix { border-collapse: collapse; width: 100%%; max-width: 620px; }
.wg-matrix.wg-matrix th { text-align: left; font-weight: 500; color: var(--wg-muted); padding: .5rem 1rem; border: 0; }
.wg-matrix.wg-matrix td { border: 1px solid var(--wg-line); padding: .75rem 1rem; }
.wg-matrix strong { display: block; font-size: 1.6rem; font-weight: 600; }

@media (max-width: 640px) {
  .wg-facts div { grid-template-columns: 1fr; gap: .1rem; }
}
</style>
"""


def current_palette() -> dict:
    """Palette matching the theme this visitor is seeing."""
    try:
        name = st.context.theme.type
    except Exception:
        name = None
    return PALETTES.get(name, PALETTES["light"])


def inject_css(palette: dict) -> None:
    variables = " ".join(f"--wg-{key}: {value};" for key, value in palette.items())
    st.markdown(CSS % variables, unsafe_allow_html=True)
