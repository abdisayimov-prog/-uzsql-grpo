"""Uzbek Latin <-> Cyrillic transliteration with digraph & initial-ye handling."""

from __future__ import annotations

import re

from .normalize import normalize_uzbek

# Multi-character Latin mappings ordered longest-first
_LAT_DIGRAPHS: list[tuple[str, str]] = [
    ("o'", "ў"),
    ("g'", "ғ"),
    ("sh", "ш"),
    ("ch", "ч"),
    ("ng", "нг"),
    ("ya", "я"),
    ("yo", "ё"),
    ("yu", "ю"),
    ("ye", "е"),
    ("ts", "ц"),
]

_LAT_SINGLE: dict[str, str] = {
    "a": "а",
    "b": "б",
    "d": "д",
    "e": "э",
    "f": "ф",
    "g": "г",
    "h": "ҳ",
    "i": "и",
    "j": "ж",
    "k": "к",
    "l": "л",
    "m": "м",
    "n": "н",
    "o": "о",
    "p": "п",
    "q": "қ",
    "r": "р",
    "s": "с",
    "t": "т",
    "u": "у",
    "v": "в",
    "x": "х",
    "y": "й",
    "z": "з",
    "'": "ъ",
}

_CYR_TO_LAT: dict[str, str] = {
    "а": "a",
    "б": "b",
    "в": "v",
    "г": "g",
    "д": "d",
    "ё": "yo",
    "ж": "j",
    "з": "z",
    "и": "i",
    "й": "y",
    "к": "k",
    "л": "l",
    "м": "m",
    "н": "n",
    "о": "o",
    "п": "p",
    "р": "r",
    "с": "s",
    "т": "t",
    "у": "u",
    "ф": "f",
    "х": "x",
    "ц": "ts",
    "ч": "ch",
    "ш": "sh",
    "ъ": "'",
    "ь": "",
    "э": "e",
    "ю": "yu",
    "я": "ya",
    "ў": "o'",
    "қ": "q",
    "ғ": "g'",
    "ҳ": "h",
}

_VOWELS_LAT = set("aeiou")
_VOWELS_CYR = set("аэиоуўёюяе")
_WORD_OR_OTHER_RE = re.compile(r"[A-Za-z'‘’ʻʼ`]+|[^A-Za-z'‘’ʻʼ`]+")
_CYR_WORD_OR_OTHER_RE = re.compile(r"[\u0400-\u04ff]+|[^\u0400-\u04ff]+")


def _apply_case(src: str, dst: str) -> str:
    if src.isupper() and len(src) > 1:
        return dst.upper()
    if src[0].isupper():
        return dst[0].upper() + dst[1:] if dst else dst
    return dst


def _convert_lat_word(word: str) -> str:
    out: list[str] = []
    i = 0
    n = len(word)
    while i < n:
        matched = False
        # Check digraphs first
        for lat, cyr in _LAT_DIGRAPHS:
            if i + len(lat) <= n and word[i : i + len(lat)].lower() == lat:
                chunk = word[i : i + len(lat)]
                # Keep "s'h" or similar rare edge cases out; handle plain digraphs
                out.append(_apply_case(chunk, cyr))
                i += len(lat)
                matched = True
                break
        if matched:
            continue

        ch = word[i]
        low = ch.lower()
        if low == "e":
            # Mid-word after consonant -> е, start/after vowel -> э
            if i > 0 and word[i - 1].lower() not in _VOWELS_LAT and word[i - 1] != "'":
                out.append("Е" if ch.isupper() else "е")
            else:
                out.append("Э" if ch.isupper() else "э")
        elif low in _LAT_SINGLE:
            mapped = _LAT_SINGLE[low]
            out.append(mapped.upper() if ch.isupper() and mapped != "ъ" else mapped)
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def latin_to_cyrillic(text: str) -> str:
    """Convert Uzbek Latin text to Cyrillic, preserving punctuation and numbers."""
    normalized = normalize_uzbek(text)
    if not normalized:
        return ""
    parts: list[str] = []
    for token in _WORD_OR_OTHER_RE.findall(normalized):
        if token and (token[0].isalpha() or token[0] == "'"):
            parts.append(_convert_lat_word(token))
        else:
            parts.append(token)
    return "".join(parts)


def _convert_cyr_word(word: str) -> str:
    out: list[str] = []
    for i, ch in enumerate(word):
        low = ch.lower()
        if low == "е":
            # Word-initial or post-vowel Cyrillic е -> ye, otherwise e
            if i == 0 or word[i - 1].lower() in _VOWELS_CYR:
                out.append("Ye" if ch.isupper() else "ye")
            else:
                out.append("E" if ch.isupper() else "e")
        elif low in _CYR_TO_LAT:
            mapped = _CYR_TO_LAT[low]
            if not mapped:
                continue
            out.append(_apply_case(ch, mapped))
        else:
            out.append(ch)
    return "".join(out)


def cyrillic_to_latin(text: str) -> str:
    """Convert Uzbek Cyrillic text to canonical Uzbek Latin."""
    if not text:
        return ""
    parts: list[str] = []
    for token in _CYR_WORD_OR_OTHER_RE.findall(text):
        if token and "\u0400" <= token[0] <= "\u04ff":
            parts.append(_convert_cyr_word(token))
        else:
            parts.append(token)
    return normalize_uzbek("".join(parts))
