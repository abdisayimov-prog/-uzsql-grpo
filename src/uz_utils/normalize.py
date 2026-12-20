"""Uzbek text normalization and script detection utilities."""

from __future__ import annotations

import re

# All apostrophe variants commonly typed in Uzbek Latin text
APOSTROPHE_VARIANTS = re.compile(r"[\u02bb\u02bc\u2018\u2019\u2032\u0060\u00b4]")
# Normalize o'/g' followed by any apostrophe to standard Uzbek modifier letter turned comma?
# We use ASCII apostrophe for model-facing canonical form to minimize tokenizer fragmentation.
CANONICAL_APOSTROPHE = "'"
MULTISPACE_RE = re.compile(r"\s+")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
LATIN_RE = re.compile(r"[A-Za-z]")


def normalize_uzbek(text: str, *, lowercase: bool = False) -> str:
    """Normalize Uzbek text apostrophes, whitespace, and optional casing.

    Uses ASCII apostrophe ``'`` as the canonical form for ``o'``, ``g'``,
    and glottal stop ``'`` so tokenizers see consistent subwords.
    """
    if not text:
        return ""
    cleaned = APOSTROPHE_VARIANTS.sub(CANONICAL_APOSTROPHE, text)
    # Remove duplicated apostrophes such as o''zbek
    cleaned = re.sub(r"'{2,}", "'", cleaned)
    # Collapse excess whitespace
    cleaned = MULTISPACE_RE.sub(" ", cleaned).strip()
    if lowercase:
        cleaned = cleaned.lower()
    return cleaned


def detect_script(text: str) -> str:
    """Classify text script as ``latin``, ``cyrillic``, ``mixed``, or ``unknown``."""
    has_cyr = bool(CYRILLIC_RE.search(text))
    has_lat = bool(LATIN_RE.search(text))
    if has_lat and has_cyr:
        return "mixed"
    if has_cyr:
        return "cyrillic"
    if has_lat:
        return "latin"
    return "unknown"
