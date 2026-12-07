"""Shared tokenization for the lexical retrievers."""

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, punctuation dropped."""
    return _TOKEN_RE.findall(text.lower())
