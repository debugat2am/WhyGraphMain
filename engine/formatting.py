import html
import re


def to_safe_html(text) -> str:
    """
    Escapes untrusted text (e.g. Gemini output) for use inside an HTML card.
    Bold (**x** or <b>x</b>) is the only formatting kept. "$" is encoded because
    Streamlit would otherwise render text between two dollar signs as math.
    """
    safe = html.escape(str(text))
    safe = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", safe)
    safe = re.sub(r"&lt;b&gt;(.*?)&lt;/b&gt;", r"<b>\1</b>", safe, flags=re.S)
    return safe.replace("$", "&#36;")


def to_safe_markdown(text) -> str:
    """Prepares text for st.markdown without unsafe HTML: escapes "$" so it isn't math."""
    text = re.sub(r"</?b>", "**", str(text))
    return re.sub(r"(?<!\\)\$", r"\\$", text)
