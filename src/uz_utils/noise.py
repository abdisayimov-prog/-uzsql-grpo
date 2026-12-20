"""Realistic Uzbek text noise generators for robustness augmentation."""

from __future__ import annotations

import random
import re

_APOSTROPHE_ALTERNATIVES = ["", "`", "’", "‘", "ʻ"]
_CONFUSIONS: list[tuple[str, str]] = [
    ("h", "x"),
    ("x", "h"),
    ("o'", "o"),
    ("g'", "g"),
    ("q", "k"),
]


def inject_apostrophe_noise(text: str, rng: random.Random | None = None) -> str:
    """Drop or mutate apostrophes in Uzbek Latin text (common user typing habit)."""
    gen = rng or random.Random()
    if "'" not in text:
        # Also test non-standard Uzbek modifier characters if present
        return re.sub(r"[‘’ʻʼ`]", lambda _: gen.choice(_APOSTROPHE_ALTERNATIVES), text)
    return re.sub(r"'", lambda _: gen.choice(_APOSTROPHE_ALTERNATIVES), text)


_PROTECTED_TOKEN_RE = re.compile(
    r"(`[^`]+`|(?<!\w)'[^']+'(?!\w)|\b[A-Za-z]+_[A-Za-z0-9_]+\b|\b\d+(?:\.\d+)?\b)"
)


def _is_protected(seg: str) -> bool:
    if not seg:
        return False
    if seg.startswith("`") and seg.endswith("`"):
        return True
    if seg.startswith("'") and seg.endswith("'") and len(seg) >= 2:
        return True
    if "_" in seg and " " not in seg:
        return True
    return seg.replace(".", "", 1).isdigit()


def inject_typo_noise(
    text: str,
    *,
    prob: float = 0.25,
    rng: random.Random | None = None,
) -> str:
    """Inject light, realistic Uzbek spelling/casing typos (h<->x, missing apostrophe, lowercase).

    Leaves backtick/single-quoted SQL literals, snake_case identifiers (e.g., ``jami_summa``),
    and numbers untouched, while allowing apostrophes inside Uzbek words (e.g., ``o'rtacha``).
    """
    gen = rng or random.Random()
    segments = _PROTECTED_TOKEN_RE.split(text)
    noisy: list[str] = []
    for seg in segments:
        if not seg or _is_protected(seg):
            noisy.append(seg)
            continue
        words = seg.split(" ")
        new_words: list[str] = []
        for w in words:
            is_uz_word = len(w) >= 4 and all(ch.isalpha() or ch == "'" for ch in w)
            if is_uz_word and gen.random() < prob:
                w_low = w.lower()
                # Prefer authentic Uzbek phonetic swaps
                applied = False
                for src, dst in _CONFUSIONS:
                    if src in w_low and gen.random() < 0.6:
                        w = w_low.replace(src, dst, 1)
                        applied = True
                        break
                if not applied and "'" not in w and len(w) >= 5:
                    # Swap two adjacent inner characters
                    idx = gen.randint(1, len(w) - 3)
                    chars = list(w)
                    chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
                    w = "".join(chars)
            new_words.append(w)
        chunk = " ".join(new_words)
        if gen.random() < 0.5:
            chunk = chunk.lower()
        noisy.append(chunk)
    return "".join(noisy)
