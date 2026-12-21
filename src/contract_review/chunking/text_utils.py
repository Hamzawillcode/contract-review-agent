"""Text helpers for chunking: noise detection, index-text cleaning, split points.

Nothing here changes Document.text. These functions decide which characters
go into a chunk's *index text* (what BM25 and the embedding model read) and
where a long clause may be split.
"""

from __future__ import annotations

import bisect
import re
from collections import Counter
from collections.abc import Iterable

_WS = re.compile(r"\s+")

# Page-number lines seen in CUAD: "12", "-12-", "- 12 -", "Page 12", "Page -12-", "Page 12 of 30".
_PAGE_MARKER = re.compile(
    r"(?:page[ \t]*[-–—]?[ \t]*\d{1,4}[ \t]*[-–—]?(?:[ \t]*of[ \t]*\d{1,4})?"
    r"|[-–—][ \t]*\d{1,4}[ \t]*[-–—]?"
    r"|\d{1,4})",
    re.IGNORECASE,
)
# EDGAR download footer, e.g. "Source: LIME ENERGY CO., 10-K, 9/9/1999" (3,324 such lines in CUAD).
_SOURCE_LINE = re.compile(r"source:.*", re.IGNORECASE)

# Common abbreviations that end in a period without ending a sentence.
_ABBREVIATIONS = frozenset(
    "inc ltd co corp no nos sec secs art arts e.g i.e etc vs v mr ms mrs dr st u.s u.k n.v s.a b.v "
    "l.l.c l.p llc plc jr sr approx para cl sch ex pp p sub subs viz cf al".split()
)
_SENTENCE_END = re.compile(r"[.!?][\"”’')\]]*(?=\s+[\"“(\[]?[A-Z0-9])")
# Enumerated sub-items: (a) (b) (iv) (1), at a line start, after 2+ spaces, or after ";" / ":".
_SUB_ITEM = re.compile(r"(?:(?<=\n)|(?<=[ \t]{2})|(?<=[;:])|(?<=[;:][ \t]))[ \t]*(?=\((?:[a-z]{1,2}|[ivxlc]{1,6}|\d{1,2})\)[ \t])")
_PARAGRAPH_BREAK = re.compile(r"\n[ \t]*\n")
_SEMICOLON = re.compile(r"(?<=;)\s+")
_WHITESPACE_RUN = re.compile(r"\s+")


def collapse_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


_TRAILING_PAGE_NUMBER = re.compile(r"\s*\d{1,4}$")


def _repeat_key(stripped: str) -> str:
    """Footer lines often differ only in a trailing page number:
    "BPC Initials ___ Sanofi Pasteur Initials ___ 1", "... ___ 2", ...
    Drop that number, but only when at least 20 characters remain, so short
    headings such as "ARTICLE 1" / "ARTICLE 2" are never merged into one key."""
    without_number = _TRAILING_PAGE_NUMBER.sub("", stripped)
    return without_number if len(without_number) >= 20 else stripped


def find_repeated_lines(text: str, min_repeats: int = 3, max_len: int = 80) -> frozenset[str]:
    """Keys of short lines that occur `min_repeats`+ times in one document: running headers/footers.

    Example: "KALLO - MOBILECARE" appears 43 times in one CUAD contract.
    """
    counts: Counter[str] = Counter()
    for line in text.split("\n"):
        stripped = collapse_ws(line)
        if 4 <= len(stripped) <= max_len and any(ch.isalpha() for ch in stripped):
            counts[_repeat_key(stripped)] += 1
    return frozenset(key for key, n in counts.items() if n >= min_repeats)


def is_noise_line(line: str, repeated: frozenset[str] = frozenset()) -> bool:
    stripped = collapse_ws(line)
    if not stripped:
        return False
    return bool(
        _PAGE_MARKER.fullmatch(stripped)
        or _SOURCE_LINE.fullmatch(stripped)
        or (repeated and _repeat_key(stripped) in repeated)
    )


_FILLER_RUN = re.compile(r"([_.\-*=~#])\1{3,}")  # "________" / "........" -> "___" / "..."


def _finish(text: str) -> str:
    # Filler runs matter because WordPiece makes every "_" or "." its own token:
    # one signature line "By: ______________________________" would otherwise
    # use 30+ of the 512-token budget.
    return collapse_ws(_FILLER_RUN.sub(r"\1\1\1", text))


class IndexTextCleaner:
    """Builds index text for any [start, end) span of ONE document.

    Noise lines (page numbers, EDGAR "Source:" footers, running headers) are
    detected once, on whole lines of the full document, and stored as
    character spans. Cleaning a span removes exactly those characters. This
    keeps token counts additive: a clause and the fragments it is split into
    are cleaned identically. (Detecting noise per fragment would wrongly treat
    a lone word such as "2018" as a page-number line.)
    """

    def __init__(self, text: str, repeated: frozenset[str] = frozenset()) -> None:
        self.text = text
        self.noise: list[tuple[int, int]] = []
        offset = 0
        for line in text.split("\n"):
            if is_noise_line(line, repeated):
                self.noise.append((offset, offset + len(line)))
            offset += len(line) + 1
        self._starts = [start for start, _ in self.noise]

    def clean(self, start: int, end: int) -> str:
        parts: list[str] = []
        cursor = start
        index = max(bisect.bisect_right(self._starts, start) - 1, 0)
        while index < len(self.noise) and self.noise[index][0] < end:
            noise_start, noise_end = self.noise[index]
            if noise_end > cursor:
                if noise_start > cursor:
                    parts.append(self.text[cursor:noise_start])
                cursor = noise_end
            index += 1
        if cursor < end:
            parts.append(self.text[cursor:end])
        return _finish(" ".join(parts))


def clean_for_index(text: str, repeated: frozenset[str] = frozenset()) -> str:
    """Index text for a whole standalone text: noise lines removed, filler runs shortened, whitespace collapsed."""
    return IndexTextCleaner(text, repeated).clean(0, len(text))


def sentence_split_points(text: str) -> list[int]:
    """Offsets (relative to `text`) just after each sentence end; abbreviations are not ends."""
    points = []
    for match in _SENTENCE_END.finditer(text):
        before = text[: match.start()]
        word = before.rsplit(None, 1)[-1].lower().strip("(\"“") if before.strip() else ""
        if word in _ABBREVIATIONS or len(word) == 1 or re.fullmatch(r"\d{1,2}(\.\d{1,2})*", word):
            continue  # "Inc.", "A.", "1.1." are not sentence ends
        points.append(match.end())
    return points


def split_points(text: str, level: str) -> list[int]:
    """Candidate split offsets inside `text` for one level of the split hierarchy."""
    if level == "paragraph":
        return [m.end() for m in _PARAGRAPH_BREAK.finditer(text)]
    if level == "sub_item":
        return [m.start() for m in _SUB_ITEM.finditer(text)]
    if level == "sentence":
        return sentence_split_points(text)
    if level == "semicolon":
        return [m.end() for m in _SEMICOLON.finditer(text)]
    if level == "word":
        return [m.end() for m in _WHITESPACE_RUN.finditer(text)]
    raise ValueError(f"unknown split level {level!r}")


SPLIT_LEVELS: tuple[str, ...] = ("paragraph", "sub_item", "sentence", "semicolon", "word")


def spans_from_points(start: int, end: int, points: Iterable[int]) -> list[tuple[int, int]]:
    """Cut [start, end) at absolute offsets `points`; drops empty/whitespace-only pieces later."""
    cuts = sorted({p for p in points if start < p < end})
    bounds = [start, *cuts, end]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]
