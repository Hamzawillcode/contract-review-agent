"""Answer normalisation for the short-answer metrics (exact match and token F1).

Exact match compares strings after normalisation, so the normalisation IS part of the metric.
It is kept small and documented:

  normalize_answer   SQuAD-style: lower-case, drop punctuation and the articles a/an/the, collapse
                     spaces; plus two contract-specific steps: number words -> digits
                     ("thirty (30) days" -> "30 days", repeated adjacent tokens collapsed) and
                     singular time units ("years" -> "year").
  canonical_dates    every date in a text as (year, month|None, day|None); handles
                     "March 12, 1999", "12th day of March, 1999", "3/12/99", "1999-03-12",
                     "12-23-2019", "March 1999", "April __, 2005" and CUAD's "[]/[]/2000"
                     (day and month left blank).

Nothing here knows the reference answer; it is applied identically to prediction and reference.
"""

from __future__ import annotations

import re
import string
import unicodedata

_ARTICLES = re.compile(r"\b(a|an|the)\b")
_UNITS = {"years": "year", "days": "day", "months": "month", "weeks": "week", "business": "business"}
_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}
_MONTHS = {
    m: i
    for i, names in enumerate(
        [("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",), ("june", "jun"),
         ("july", "jul"), ("august", "aug"), ("september", "sep", "sept"), ("october", "oct"), ("november", "nov"),
         ("december", "dec")],
        start=1,
    )
    for m in names
}
_MONTH_RE = r"(january|february|march|april|may|june|july|august|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\.?"


def _numbers_to_digits(tokens: list[str]) -> list[str]:
    """'one hundred twenty' -> '120', 'thirty' -> '30'; then collapse adjacent duplicates."""
    out: list[str] = []
    i = 0
    while i < len(tokens):
        if tokens[i] in _NUMBERS:
            value = 0
            current = 0
            j = i
            while j < len(tokens) and tokens[j] in _NUMBERS:
                n = _NUMBERS[tokens[j]]
                if n == 100:
                    current = max(current, 1) * 100
                else:
                    current += n
                j += 1
            value += current
            out.append(str(value))
            i = j
        else:
            out.append(tokens[i])
            i += 1
    collapsed: list[str] = []
    for token in out:
        if not collapsed or collapsed[-1] != token:
            collapsed.append(token)
    return collapsed


def _is_punctuation(ch: str) -> bool:
    # ASCII punctuation plus every Unicode punctuation character (curly quotes, dashes, ...).
    return ch in string.punctuation or unicodedata.category(ch).startswith("P")


def normalize_answer(text: str | None) -> str:
    if not text:
        return ""
    text = text.lower().replace("-", " ").replace("/", " ")
    text = "".join(" " if _is_punctuation(ch) else ch for ch in text)
    text = _ARTICLES.sub(" ", text)
    tokens = text.split()
    tokens = [_UNITS.get(t, t) for t in _numbers_to_digits(tokens)]
    return " ".join(tokens)


def _year(value: str) -> int:
    year = int(value)
    if year < 100:
        year += 1900 if year > 30 else 2000
    return year


def canonical_dates(text: str | None) -> list[tuple[int, int | None, int | None]]:
    """All dates found in `text`, in order of appearance, as (year, month, day)."""
    if not text:
        return []
    t = text.lower().replace(",", ", ")
    found: list[tuple[int, tuple[int, int | None, int | None]]] = []
    used: list[tuple[int, int]] = []

    def add(match: re.Match, value: tuple[int, int | None, int | None]) -> None:
        span = match.span()
        if any(a < span[1] and span[0] < b for a, b in used):
            return
        used.append(span)
        found.append((span[0], value))

    for m in re.finditer(r"\[\]\s*/\s*\[\]\s*/\s*(\d{2,4})", t):  # CUAD: [ ]/[ ]/2000
        add(m, (_year(m.group(1)), None, None))
    for m in re.finditer(r"\[\]\s*/\s*(\d{1,2})\s*/\s*(\d{2,4})", t):
        add(m, (_year(m.group(2)), None, int(m.group(1))))
    for m in re.finditer(r"(\d{1,2})\s*/\s*\[\]\s*/\s*(\d{2,4})", t):
        add(m, (_year(m.group(2)), int(m.group(1)), None))
    for m in re.finditer(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", t):
        add(m, (int(m.group(1)), int(m.group(2)), int(m.group(3))))
    for m in re.finditer(r"\b(\d{1,2})-(\d{1,2})-(\d{4})\b", t):  # 12-23-2019 (US order)
        add(m, (int(m.group(3)), int(m.group(1)), int(m.group(2))))
    for m in re.finditer(_MONTH_RE + r"\s+_+\s*,?\s*(\d{4})\b", t):  # "April __, 2005" (day left blank)
        add(m, (int(m.group(2)), _MONTHS[m.group(1)], None))
    for m in re.finditer(r"\b(\d{1,2})\s*/\s*(\d{1,2})\s*/\s*(\d{2,4})\b", t):
        first, second = int(m.group(1)), int(m.group(2))
        if first > 12 >= second:  # day/month order (29/3/18)
            first, second = second, first
        add(m, (_year(m.group(3)), first, second))
    # "12th day of March, 1999"; the suffix may be split by PDF extraction ("17t h day").
    for m in re.finditer(r"\b(\d{1,2})(?:st|nd|rd|th|s t|n d|r d|t h)?\s+(?:day\s+)?(?:of\s+)?" + _MONTH_RE + r"\s*,?\s*(\d{4})\b", t):
        add(m, (int(m.group(3)), _MONTHS[m.group(2)], int(m.group(1))))
    for m in re.finditer(_MONTH_RE + r"\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s*(\d{4})\b", t):
        add(m, (int(m.group(3)), _MONTHS[m.group(1)], int(m.group(2))))
    for m in re.finditer(_MONTH_RE + r"\s*,?\s*(\d{4})\b", t):
        add(m, (int(m.group(2)), _MONTHS[m.group(1)], None))
    for m in re.finditer(r"(?<![\d/])(19\d{2}|20\d{2})(?![\d/])", t):  # a bare year (blank-date contracts)
        add(m, (int(m.group(1)), None, None))
    return [value for _, value in sorted(found)]


def date_tokens(value: tuple[int, int | None, int | None]) -> list[str]:
    year, month, day = value
    return [f"y{year}"] + ([f"m{month}"] if month else []) + ([f"d{day}"] if day else [])
