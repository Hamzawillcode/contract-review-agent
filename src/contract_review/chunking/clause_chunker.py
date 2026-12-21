"""Clause-aware chunking of contracts.

Why clause-aware? Lawyers, and CUAD's labels, think in clauses: "the
termination clause", "the non-compete in 8.2". Fixed-size windows cut clauses
in half and glue unrelated clauses together. This chunker:

  1. finds clause boundaries: EXHIBIT/SCHEDULE, ARTICLE, Section N, numbered
     headings (1. / 1.1 / 2.2.2.) and ALL-CAPS heading lines. It looks at line
     starts AND mid-line after 2+ spaces, because many CUAD texts put a whole
     page on one line. A numbered marker after ONE space mid-line
     ("...rights. 2. Compensation. 2.1 Wages...") is accepted only if it
     continues the clause numbering (after 3.4: 3.4.1, 3.5, 4 or 4.1) and follows
     sentence punctuation or a heading, which rejects inline lists, amounts and
     cross-references;
  2. turns the text between boundaries into clause units, each with a heading
     path such as "ARTICLE 5 TERMINATION > 5.2 Notice";
  3. merges units that are only a heading (or tiny fragments) into a neighbour;
  4. splits units longer than `max_tokens`, trying paragraph breaks, then
     (a)/(i) sub-items, then sentences, then semicolons, then words, with
     overlap only between parts of the same clause;
  5. emits Chunks with exact character offsets into Document.text, page
     numbers (when the source has pages) and the index text that BM25 and the
     embedding model will read.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field

from contract_review.chunking import text_utils as tu
from contract_review.chunking.tokens import TokenCounter
from contract_review.config import ChunkingSettings
from contract_review.models import Chunk, Document

log = logging.getLogger(__name__)

CHUNKER_VERSION = "1.1"  # 1.1: sequence-checked run-on numbering

# A marker counts as a boundary at the start of a line (after indentation) or
# mid-line after a run of 2+ spaces/tabs (block-formatted CUAD pages).
_LINE_OR_GAP = r"(?:^[ \t]*|(?<=[ \t]{2}))"
_HEADINGISH_AFTER = r"(?=[ \t]+[A-Z\"“(\[]|[ \t]*$|[ \t]*[-–—:])"

# (kind, compiled pattern, priority). When two patterns match at the same
# offset, the lower priority number wins.
_PATTERNS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    (
        "exhibit",
        re.compile(
            r"^[ \t]*(?P<marker>(?:EXHIBIT|SCHEDULE|ANNEX|APPENDIX|ATTACHMENT|ADDENDUM)[ \t]+[A-Z0-9][A-Z0-9.\-]{0,7})(?![A-Za-z0-9])",
            re.M,
        ),
        0,
    ),
    (
        "article",
        re.compile(r"^[ \t]*(?P<marker>(?:ARTICLE|Article)[ \t]+(?:[IVXLC]+|\d{1,2})(?![A-Za-z0-9])\.?)", re.M),
        1,
    ),
    (
        "section",
        re.compile(
            _LINE_OR_GAP
            + r"(?P<marker>(?:SECTION|Section)[ \t]+(?P<num>\d{1,2}(?:\.\d{1,2}){0,3})\.?)"
            + _HEADINGISH_AFTER,
            re.M,
        ),
        2,
    ),
    (
        "decimal",
        # "1.1" / "2.2.2." (dot optional after multi-level) or "12." (dot required for one level),
        # followed by whitespace and a capital letter / quote / bracket.
        re.compile(
            _LINE_OR_GAP
            + r"(?P<marker>(?P<num>\d{1,2}(?:\.\d{1,2}){1,3})\.?|(?P<num1>\d{1,2})\.)(?=[ \t]+[A-Z\"“(\[])",
            re.M,
        ),
        3,
    ),
    ("heading", re.compile(r"^[ \t]*(?P<marker>[A-Z][A-Z0-9 ,&'’\-/()]{2,60}[A-Z)])[ \t]*$", re.M), 4),
)

# Run-on numbering: an ARTICLE / Section / decimal marker after ONE space, mid-line
# ("...Shares. ARTICLE VI REGISTRATION RIGHTS Section 6.1 Demand Registration. (a) ...").
# Accepted only when it continues the numbering sequence (see _continues_numbering) AND
# what precedes it is
#   * sentence punctuation or an upper-case letter: "...rights. 2.1 Wages" / "2. GENERAL, SCOPE 2.1 During"
#   * or a short Title Case heading right after the parent marker: "1. Grant of Rights 1.1 Subject"
_RUN_ON_STRONG_BEFORE = frozenset('.;:!?)]"”’')
_RUN_ON_MARKER = re.compile(
    r"(?<=[^\s\d] )(?P<marker>"
    r"(?:ARTICLE|Article)[ \t]+(?P<anum>[IVXLC]+|\d{1,2})(?![A-Za-z0-9])\.?"
    r"|(?:SECTION|Section)[ \t]+(?P<snum>\d{1,2}(?:\.\d{1,2}){0,3})\.?"
    r"|(?P<num>\d{1,2}(?:\.\d{1,2}){1,3})\.?"
    r"|(?P<num1>\d{1,2})\."
    r")(?=[ \t]+[A-Z\"“(\[])"
)
_CAPS_TITLE = re.compile(r"(?P<t>[A-Z][A-Z0-9,&'’\-/() ]{1,60}?[A-Z)])(?=\s+(?:[A-Z][a-z]|\d|[\"“(]))")
_ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def _parse_number(number: str) -> tuple[int, ...]:
    """ "5" -> (5,), "5.2" -> (5, 2), "1.01" -> (1, 1), "XIV" -> (14,)."""
    if number and all(ch in _ROMAN for ch in number):
        total = 0
        for ch, nxt in zip(number, [*number[1:], None]):
            value = _ROMAN[ch]
            total += -value if nxt is not None and _ROMAN[nxt] > value else value
        return (total,)
    return tuple(int(part) for part in number.split("."))


def _is_short_heading(gap: str) -> bool:
    """'Grant of Rights' / 'DUTIES OF TODOS': a heading title between a marker and its first child."""
    phrase = tu.collapse_ws(gap).strip(" .:-–—")
    return (
        bool(phrase)
        and len(phrase) <= 80
        and len(phrase.split()) <= 8
        and not re.search(r"[.;:]\s", phrase)
        and (phrase.isupper() or _is_title_case(phrase))
    )


def _continues_numbering(previous: tuple[int, ...] | None, number: tuple[int, ...]) -> bool:
    """Is `number` a plausible next clause number after `previous`?

    Accepts the first child (3 -> 3.1), the next sibling (3.4 -> 3.5) and the
    next sibling of an ancestor, optionally with its first child (3.7 -> 4 or 4.1).
    One skipped number is tolerated (3.4 -> 3.6, 3 -> 3.2), so a single marker the
    patterns missed does not block every later marker of that section.
    """
    previous = previous or (0,)
    for step in (1, 2):
        if number == previous + (step,):
            return True
        for depth in range(len(previous)):
            sibling = previous[:depth] + (previous[depth] + step,)
            if number in (sibling, sibling + (1,)):
                return True
    return False


_FILING_HEADER_CHARS = 300  # "EXHIBIT 10.6" at the very top of an SEC filing is not a contract exhibit
_SMALL_WORDS = frozenset("a an and or of the to for in on by with at as from upon under its into per vs".split())
_NEXT_LINE_TITLE = re.compile(r"[ \t]*\n(?:[ \t]*\n)?[ \t]*(?P<t>[^\n]{1,80})")


@dataclass
class _Boundary:
    pos: int
    kind: str
    level: int
    label: str


@dataclass
class _Unit:
    start: int
    end: int
    kind: str
    level: int
    label: str
    ancestors: str = ""
    path: str = ""
    tokens: int = 0
    heading_only: bool = False


@dataclass
class _Piece:
    start: int
    end: int
    units: list[_Unit]
    header: str
    part: int
    parts: int


@dataclass
class _Segment:
    start: int
    end: int
    tokens: int


@dataclass
class ChunkingReport:
    """Per-document statistics, printed by `cra chunk` and logged during ingestion."""

    boundaries: int = 0
    units: int = 0
    groups: int = 0
    chunks: int = 0
    split_clauses: int = 0
    over_limit: int = 0
    kinds: dict[str, int] = field(default_factory=dict)


def _is_title_case(phrase: str) -> bool:
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'’\-]*", phrase) if w.lower() not in _SMALL_WORDS]
    return bool(words) and all(w[0].isupper() for w in words)


def _title_from_rest(rest: str) -> str:
    """Heading title after a marker: '1.3  Term.  The term...' -> 'Term'."""
    if not rest:
        return ""
    stripped = rest.rstrip(".: ")
    # The rest of the line is itself a short heading: "ESTABLISHMENT OF DISTRIBUTORSHIP".
    if len(rest) <= 80 and len(rest.split()) <= 10:
        # ALL-CAPS headings may contain ";" ("RIGHT OF FIRST REFUSAL; CHANGE IN CONTROL").
        if stripped.isupper() and not re.search(r"[.:]\s", stripped):
            return stripped
        if _is_title_case(stripped) and not re.search(r"[.;:]\s", stripped):
            return stripped
    # A short run-in title ending in a period: "Grant and Acceptance. Company hereby ...".
    match = re.match(r"(?P<t>[^.;:]{1,70}?)[.:](?:\s|$)", rest)
    if match:
        candidate = match.group("t").strip()
        if 1 <= len(candidate.split()) <= 8 and (candidate.isupper() or _is_title_case(candidate)):
            return candidate
    # A leading ALL-CAPS title with no punctuation: "DEFINITIONS The following terms ...".
    match = _CAPS_TITLE.match(rest)
    if match and len(match.group("t").split()) <= 8 and re.search(r"[A-Z]{3}", match.group("t")):
        return match.group("t")
    return ""


class ClauseAwareChunker:
    def __init__(self, settings: ChunkingSettings, token_counter: TokenCounter) -> None:
        self.settings = settings
        self.counter = token_counter

    @property
    def fingerprint(self) -> str:
        """Changes whenever chunk boundaries could change: settings, tokenizer or code version."""
        payload = json.dumps(
            {"version": CHUNKER_VERSION, "settings": asdict(self.settings), "tokens": self.counter.name},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:12]

    # ------------------------------------------------------------------ public API
    def chunk(self, document: Document) -> list[Chunk]:
        chunks, _ = self.chunk_with_report(document)
        return chunks

    def chunk_with_report(self, document: Document) -> tuple[list[Chunk], ChunkingReport]:
        text = document.text
        report = ChunkingReport()
        if not text.strip():
            return [], report
        repeated = tu.find_repeated_lines(text)
        cleaner = tu.IndexTextCleaner(text, repeated)
        boundaries = self._find_boundaries(text, repeated)
        units = self._build_units(text, boundaries, cleaner)
        self._assign_paths(units)
        self._measure(units, cleaner)
        groups = self._merge_small(units)
        pieces: list[_Piece] = []
        for group in groups:
            pieces.extend(self._split_group(group, cleaner))
        chunks = self._emit(document, pieces, cleaner, structured=bool(boundaries))

        report.boundaries = len(boundaries)
        report.units = len(units)
        report.groups = len(groups)
        report.chunks = len(chunks)
        report.split_clauses = sum(1 for p in pieces if p.part == 1 and p.parts > 1)
        report.over_limit = sum(1 for c in chunks if c.token_count > self.settings.max_tokens)
        for c in chunks:
            report.kinds[c.chunk_type] = report.kinds.get(c.chunk_type, 0) + 1
        return chunks, report

    # ------------------------------------------------------------------ step 1: boundaries
    def _find_boundaries(self, text: str, repeated: frozenset[str]) -> list[_Boundary]:
        candidates = []
        numbers: dict[int, tuple[tuple[int, ...], int]] = {}  # position -> (clause number, marker end)
        for kind, pattern, priority in _PATTERNS:
            for match in pattern.finditer(text):
                pos = match.start("marker")
                marker = tu.collapse_ws(match.group("marker"))
                if kind == "heading":
                    if len(marker.split()) > 8 or not re.search(r"[A-Z]{3}", marker) or tu.is_noise_line(marker, repeated):
                        continue
                    level = 1
                elif kind == "exhibit":
                    if pos < _FILING_HEADER_CHARS:
                        continue
                    level = 0
                elif kind == "article":
                    level = 1
                    number = marker.split()[-1].rstrip(".")
                    numbers.setdefault(pos, (_parse_number(number), match.end("marker")))
                else:  # section / decimal: depth of the number = level ("5" -> 1, "5.2" -> 2)
                    number = match.group("num") or match.groupdict().get("num1") or ""
                    level = number.count(".") + 1
                    numbers.setdefault(pos, (_parse_number(number), match.end("marker")))
                candidates.append((pos, priority, kind, level, marker, match.end("marker")))
        candidates.extend(self._run_on_candidates(text, numbers))

        candidates.sort(key=lambda c: (c[0], c[1]))
        positions = sorted({c[0] for c in candidates})
        boundaries: list[_Boundary] = []
        claimed_until = -1  # a heading title consumed from the next line cannot start another boundary
        last_pos = -1
        for pos, _priority, kind, level, marker, marker_end in candidates:
            if pos == last_pos or pos < claimed_until:
                continue
            last_pos = pos
            # A title never runs into the next marker: "2. DISTRIBUTORSHIP     2.1. Appointment..."
            next_index = bisect.bisect_right(positions, pos)
            limit = positions[next_index] if next_index < len(positions) else len(text)
            title, title_end = self._title(text, kind, marker_end, limit, repeated)
            if title_end is not None:
                claimed_until = title_end
            label = marker if kind == "heading" else tu.collapse_ws(f"{marker} {title}")
            boundaries.append(_Boundary(pos=pos, kind=kind, level=level, label=label))
        return boundaries

    @staticmethod
    def _run_on_candidates(text: str, numbers: dict[int, tuple[tuple[int, ...], int]]) -> list[tuple]:
        """Mid-line ARTICLE / Section / decimal markers after ONE space that continue the numbering.

        Walks all numbered markers in text order. Markers found by the normal
        patterns always update the "previous number"; run-on ones only when accepted.
        Returns candidates in the same tuple shape as the normal patterns produce.
        """
        run_on = {}
        for match in _RUN_ON_MARKER.finditer(text):
            pos = match.start("marker")
            before = text[pos - 2]
            if pos in numbers or not (before in _RUN_ON_STRONG_BEFORE or before.isalpha()):
                continue
            if match.group("anum"):
                kind, priority, number, level = "article", 1, match.group("anum"), 1
            elif match.group("snum"):
                kind, priority, number = "section", 2, match.group("snum")
                level = number.count(".") + 1
            else:
                kind, priority, number = "decimal", 3, match.group("num") or match.group("num1")
                level = number.count(".") + 1
            weak = before.islower()  # needs a short heading between the parent marker and this one
            run_on[pos] = (_parse_number(number), kind, priority, level, tu.collapse_ws(match.group("marker")), match.end("marker"), weak)
        accepted = []
        previous: tuple[int, ...] | None = None
        previous_end: int | None = None
        for pos in sorted(numbers.keys() | run_on.keys()):
            if pos in numbers:
                previous, previous_end = numbers[pos]
                continue
            number, kind, priority, level, marker, marker_end, weak = run_on[pos]
            if weak and (previous_end is None or not _is_short_heading(text[previous_end:pos])):
                continue
            if _continues_numbering(previous, number):
                accepted.append((pos, priority, kind, level, marker, marker_end))
                previous, previous_end = number, marker_end
        return accepted

    def _title(
        self, text: str, kind: str, marker_end: int, limit: int, repeated: frozenset[str]
    ) -> tuple[str, int | None]:
        if kind == "heading":
            return "", None
        line_end = text.find("\n", marker_end)
        line_end = len(text) if line_end == -1 else line_end
        rest = tu.collapse_ws(text[marker_end : min(line_end, limit, marker_end + 240)]).lstrip(".:-–— ")
        if not rest and kind in {"article", "section", "exhibit"}:
            # Title on the next line: "ARTICLE V\n\nTERMINATION"
            nxt = _NEXT_LINE_TITLE.match(text, line_end)
            if nxt:
                candidate = tu.collapse_ws(nxt.group("t"))
                if candidate.isupper() and len(candidate.split()) <= 10 and not tu.is_noise_line(candidate, repeated):
                    return candidate.rstrip(".:"), nxt.end("t")
            return "", None
        return _title_from_rest(rest), None

    # ------------------------------------------------------------------ step 2: units + heading paths
    def _build_units(self, text: str, boundaries: list[_Boundary], cleaner: tu.IndexTextCleaner) -> list[_Unit]:
        if not boundaries:
            return [_Unit(start=0, end=len(text), kind="unstructured", level=1, label="")]
        units: list[_Unit] = []
        first = boundaries[0].pos
        if first > 0 and cleaner.clean(0, first):
            units.append(_Unit(start=0, end=first, kind="preamble", level=1, label="Preamble"))
        for boundary, nxt in zip(boundaries, [*boundaries[1:], None]):
            end = nxt.pos if nxt else len(text)
            units.append(_Unit(start=boundary.pos, end=end, kind=boundary.kind, level=boundary.level, label=boundary.label))
        return units

    @staticmethod
    def _assign_paths(units: list[_Unit]) -> None:
        stack: list[tuple[int, str]] = []
        for unit in units:
            if unit.kind in {"preamble", "unstructured"}:
                unit.ancestors, unit.path = "", unit.label
                continue
            while stack and stack[-1][0] >= unit.level:
                stack.pop()
            unit.ancestors = " > ".join(label for _, label in stack)
            stack.append((unit.level, unit.label))
            unit.path = " > ".join(label for _, label in stack)

    def _measure(self, units: list[_Unit], cleaner: tu.IndexTextCleaner) -> None:
        bodies = [cleaner.clean(u.start, u.end) for u in units]
        body_tokens = self.counter.count_many(bodies)
        label_tokens = self.counter.count_many([u.label for u in units])
        for index, (unit, n_body, n_label) in enumerate(zip(units, body_tokens, label_tokens)):
            unit.tokens = n_body
            if unit.kind in {"preamble", "unstructured"}:
                continue
            nxt = units[index + 1] if index + 1 < len(units) else None
            unit.heading_only = (
                n_body - n_label <= 1  # nothing (beyond one stray token) except the heading itself
                # or a very short parent line directly followed by its own child ("2. ..." then "2.1 ...")
                or (n_body < self.settings.min_tokens and nxt is not None and nxt.level > unit.level)
            )

    # ------------------------------------------------------------------ step 3: merge headings / fragments
    def _merge_small(self, units: list[_Unit]) -> list[list[_Unit]]:
        groups: list[list[_Unit]] = []
        carry: list[_Unit] = []  # heading-only units waiting for their first content unit
        for index, unit in enumerate(units):
            if unit.heading_only and index < len(units) - 1:
                carry.append(unit)
                continue
            group, carry = [*carry, unit], []
            group_tokens = sum(u.tokens for u in group)
            previous = groups[-1] if groups else None
            if (
                group_tokens < self.settings.min_tokens
                and previous is not None
                and previous[-1].ancestors == unit.ancestors
                and sum(u.tokens for u in previous) + group_tokens <= self.settings.max_tokens
            ):
                previous.extend(group)  # tiny fragment: attach to the previous unit of the same section
            else:
                groups.append(group)

        # Second pass: a fragment that is still tiny (e.g. a 4-token preamble "EXHIBIT 10.6",
        # which has no previous unit) joins the NEXT group if it belongs to the same section.
        merged: list[list[_Unit]] = []
        for index, group in enumerate(groups):
            tokens = sum(u.tokens for u in group)
            nxt = groups[index + 1] if index + 1 < len(groups) else None
            if (
                tokens < self.settings.min_tokens
                and nxt is not None
                and nxt[0].ancestors == group[-1].ancestors
                and tokens + sum(u.tokens for u in nxt) <= self.settings.max_tokens
            ):
                nxt[:0] = group
            else:
                merged.append(group)
        return merged

    # ------------------------------------------------------------------ step 4: split oversized clauses
    def _split_group(self, group: list[_Unit], cleaner: tu.IndexTextCleaner) -> list[_Piece]:
        start, end = group[0].start, group[-1].end
        main = next((u for u in group if not u.heading_only), group[-1])
        use_header = self.settings.include_heading_in_index_text
        has_real_heading = main.kind not in {"preamble", "unstructured"}
        first_header = group[0].ancestors if use_header else ""
        # Later parts lack the heading line, so they repeat the full path (only if it is a real heading).
        later_header = main.path if use_header and has_real_heading else ""
        header_tokens = self.counter.count(first_header) if first_header else 0
        if header_tokens + sum(u.tokens for u in group) <= self.settings.max_tokens:
            return [_Piece(start, end, group, first_header, 1, 1)]

        later_tokens = self.counter.count(later_header) if later_header else 0
        budget_first = self.settings.max_tokens - header_tokens
        budget_later = self.settings.max_tokens - later_tokens
        segments = self._segments(cleaner, start, end, min(budget_first, budget_later))
        packed = self._pack(segments, budget_first, budget_later)
        # If the first piece is only the heading line ("9. CONFIDENTIALITY") because the first
        # paragraph did not fit beside it, fold it into the second piece. That piece's budget
        # already reserved room for the full heading path, so the result normally still fits;
        # we verify with an exact count before folding.
        if len(packed) > 1 and sum(segments[i].tokens for i in packed[0]) < max(self.settings.min_tokens, 12):
            fold_start = segments[packed[0][0]].start
            fold_end = segments[packed[1][-1]].end
            body = cleaner.clean(fold_start, fold_end)
            folded_tokens = self.counter.count(f"{first_header}\n{body}" if first_header else body)
            if folded_tokens <= self.settings.max_tokens:
                packed = [packed[0] + [i for i in packed[1] if i not in packed[0]], *packed[2:]]
        pieces = []
        for index, members in enumerate(packed):
            piece_start, piece_end = segments[members[0]].start, segments[members[-1]].end
            pieces.append(
                _Piece(piece_start, piece_end, group, first_header if index == 0 else later_header, index + 1, len(packed))
            )
        return pieces

    def _segments(self, cleaner: tu.IndexTextCleaner, start: int, end: int, budget: int) -> list[_Segment]:
        """Cut [start, end) into segments of <= budget tokens, preferring the coarsest split level."""
        result: list[_Segment] = []

        def recurse(a: int, b: int, level_index: int) -> None:
            tokens = self.counter.count(cleaner.clean(a, b))
            if tokens == 0:
                return  # whitespace or noise only
            if tokens <= budget:
                result.append(_Segment(a, b, tokens))
                return
            if level_index >= len(tu.SPLIT_LEVELS):
                # A single "word" longer than the budget (e.g. a long run of underscores): cut by characters.
                pieces = math.ceil(tokens / budget)
                step = math.ceil((b - a) / pieces)
                for cut in range(a, b, step):
                    recurse(cut, min(cut + step, b), level_index)
                return
            level = tu.SPLIT_LEVELS[level_index]
            points = [a + p for p in tu.split_points(cleaner.text[a:b], level)]
            spans = tu.spans_from_points(a, b, points)
            if len(spans) <= 1:
                recurse(a, b, level_index + 1)
                return
            for sub_start, sub_end in spans:
                recurse(sub_start, sub_end, level_index + 1)

        recurse(start, end, 0)
        return result

    def _pack(self, segments: list[_Segment], budget_first: int, budget_later: int) -> list[list[int]]:
        """Greedily pack segments into pieces; each new piece re-uses the previous piece's
        trailing segments (up to overlap_tokens) so context carries across the split."""
        overlap = self.settings.overlap_tokens
        pieces: list[list[int]] = []
        current: list[int] = []
        current_tokens = 0
        budget = budget_first
        index = 0
        while index < len(segments):
            segment = segments[index]
            if current and current_tokens + segment.tokens > budget:
                pieces.append(current)
                carried: list[int] = []
                carried_tokens = 0
                for previous in reversed(current):
                    if carried_tokens + segments[previous].tokens > overlap:
                        break
                    carried.insert(0, previous)
                    carried_tokens += segments[previous].tokens
                budget = budget_later
                while carried and carried_tokens + segment.tokens > budget:  # always make progress
                    carried_tokens -= segments[carried.pop(0)].tokens
                current, current_tokens = carried, carried_tokens
                continue
            current.append(index)
            current_tokens += segment.tokens
            index += 1
        if current:
            pieces.append(current)
        return pieces

    # ------------------------------------------------------------------ step 5: emit chunks
    def _emit(self, document: Document, pieces: list[_Piece], cleaner: tu.IndexTextCleaner, structured: bool) -> list[Chunk]:
        text = document.text
        drafts = []
        for piece in pieces:
            start, end = piece.start, piece.end
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            body = cleaner.clean(start, end)
            if not body:
                continue
            index_text = f"{piece.header}\n{body}" if piece.header else body
            drafts.append((piece, start, end, index_text))

        token_counts = self.counter.count_many([d[3] for d in drafts])
        chunks: list[Chunk] = []
        for chunk_index, ((piece, start, end, index_text), tokens) in enumerate(zip(drafts, token_counts)):
            main = next((u for u in piece.units if not u.heading_only), piece.units[-1])
            if not structured:
                chunk_type = "unstructured"
            elif main.kind == "preamble":
                chunk_type = "preamble"
            elif piece.parts > 1:
                chunk_type = "clause_part"
            else:
                chunk_type = "clause"
            if tokens > self.settings.max_tokens:
                log.warning("%s chunk %d has %d tokens (> max_tokens %d)", document.document_id, chunk_index, tokens, self.settings.max_tokens)
            chunks.append(
                Chunk(
                    chunk_id=f"{document.document_id}#c{chunk_index:04d}",
                    document_id=document.document_id,
                    chunk_index=chunk_index,
                    text=text[start:end],
                    index_text=index_text,
                    char_start=start,
                    char_end=end,
                    page_start=document.page_at(start),
                    page_end=document.page_at(end - 1),
                    heading_path=main.path or None,
                    chunk_type=chunk_type,
                    token_count=tokens,
                    metadata={
                        "labels": [u.label for u in piece.units if u.label],
                        "kind": main.kind,
                        "level": main.level,
                        "part": piece.part,
                        "parts": piece.parts,
                    },
                )
            )
        return chunks
