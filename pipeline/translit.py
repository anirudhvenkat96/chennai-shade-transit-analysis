"""Rough transliteration of local-script names. The last resort in naming: its
spellings are poor, so every name it produces is flagged for review.

To support another script, add its function to SCHEMES.
"""

from __future__ import annotations

import unicodedata

# Tamil, from April 2026's transliterate_names.py, with the visarga rule.
_CONSONANTS = {
    "க": "k", "ங": "ng", "ச": "ch", "ஞ": "ny", "ட": "t", "ண": "n", "த": "th", "ந": "n",
    "ன": "n", "ப": "p", "ம": "m", "ய": "y", "ர": "r", "ற": "tr", "ல": "l", "ள": "l",
    "ழ": "zh", "வ": "v", "ஶ": "sh", "ஷ": "sh", "ஸ": "s", "ஹ": "h", "ஜ": "j",
}
_VOWELS = {
    "அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ii", "உ": "u", "ஊ": "uu", "எ": "e", "ஏ": "ee",
    "ஐ": "ai", "ஒ": "o", "ஓ": "oo", "ஔ": "au",
}
_SIGNS = {
    "ா": "aa", "ி": "i", "ீ": "ii", "ு": "u", "ூ": "uu",
    "ெ": "e", "ே": "ee", "ை": "ai", "ொ": "o", "ோ": "oo",
    "ௌ": "au",
}
_VIRAMA = "்"                          # removes a consonant's inherent "a"
_MARKS = {"ஂ": "m", "ஃ": "h"}     # anusvara, visarga


def _tamil(text: str) -> str:
    out, i = [], 0
    while i < len(text):
        c = text[i]
        following = text[i + 1] if i + 1 < len(text) else ""
        if c in _CONSONANTS:
            if following == _VIRAMA:
                out.append(_CONSONANTS[c])
                i += 2
                continue
            if following in _SIGNS:
                out.append(_CONSONANTS[c] + _SIGNS[following])
                i += 2
                continue
            out.append(_CONSONANTS[c] + "a")
        elif c != _VIRAMA:
            out.append(_VOWELS.get(c) or _SIGNS.get(c) or _MARKS.get(c) or c)
        i += 1
    return "".join(out)


def _keep_as_is(text: str) -> str:
    """No transliterator yet: the text is returned unchanged. Naming flags every
    name that reaches this step, so a name in this script goes to review and is
    never published silently."""
    return text


SCHEMES = {"tamil": _tamil, "gujarati": _keep_as_is}


def transliterate(text: str, scheme: str) -> str:
    # NFC first: a vowel sign typed as two code points must become one, or it is
    # read as two vowels.
    roman = SCHEMES[scheme](unicodedata.normalize("NFC", text))
    return " ".join(w[:1].upper() + w[1:] for w in roman.split())
