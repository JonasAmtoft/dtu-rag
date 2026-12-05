import re

from flask import g, has_request_context


def current_request_id() -> str:
    """The current Flask request's id, or '-' outside a request."""
    if has_request_context():
        return getattr(g, "request_id", "-")
    return "-"


def preview_text(value: str | None, limit: int = 160) -> str:
    """The text on one line with whitespace collapsed, cut to limit characters."""
    text = re.sub(r"\s+", " ", value or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "..."
