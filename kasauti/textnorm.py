"""Text normalisation for Indic / code-mixed transcripts.

Design rules (each one changes WER, so each is explicit and switchable):
  * NFC only. NFKC can merge distinct Indic characters, so it is not used.
  * Punctuation/symbols are stripped, but combining marks (matras, virama, anusvara) are kept:
    stripping them would silently turn "मीटिंग" into garbage.
  * Native digits (०-९, ௧ ...) are mapped to ASCII digits.
  * ZWJ/ZWNJ are removed (they are rendering hints, not content).
  * Optional nukta folding (क़ -> क) for scoring Hindi ASR that is inconsistent about nukta.
  * Optional transliteration lexicon (TSV: variant<TAB>canonical) so that "meeting" and
    "मीटिंग" can be scored as the same word when a team decides that is the desired policy.
"""
from __future__ import annotations

import unicodedata

NUKTA = "\u093c"
_ZW = {"\u200c", "\u200d", "\u200b", "\ufeff"}


def normalize(text: str, *, lowercase: bool = True, fold_nukta: bool = False,
              lexicon: dict[str, str] | None = None) -> list[str]:
    text = unicodedata.normalize("NFC", text)
    if lowercase:
        text = text.casefold()
    out = []
    for ch in text:
        if ch in _ZW:
            continue
        cat = unicodedata.category(ch)
        if cat == "Nd":
            out.append(str(unicodedata.digit(ch)))
        elif cat[0] in "PS" or cat in ("Cc", "Cf"):
            out.append(" ")
        elif fold_nukta and ch == NUKTA:
            continue
        else:
            out.append(ch)
    toks = "".join(out).split()
    if lexicon:
        toks = [lexicon.get(t, t) for t in toks]
    return toks


def load_lexicon(path: str) -> dict[str, str]:
    lex: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if line and not line.startswith("#") and "\t" in line:
                a, b = line.split("\t", 1)
                lex[unicodedata.normalize("NFC", a).casefold()] = unicodedata.normalize("NFC", b).casefold()
    return lex


def script_of(token: str) -> str:
    """Dominant script of a token: latin, devanagari, tamil, telugu, ... or 'other'/'num'."""
    counts: dict[str, int] = {}
    for ch in token:
        if not ch.isalpha():
            if ch.isdigit():
                counts["num"] = counts.get("num", 0) + 1
            continue
        try:
            name = unicodedata.name(ch).split()[0].lower()
        except ValueError:
            name = "other"
        counts[name] = counts.get(name, 0) + 1
    if not counts:
        return "other"
    return max(counts, key=counts.get)
