"""Structured-output parsing: model reply text -> validated GroundedAnswer, or a classified error.

The same function parses both output modes:
  * schema mode - the API constrained decoding to the JSON schema, so the text should be pure JSON;
  * prompt mode - the model was only asked for JSON, so the reply may be wrapped in a Markdown
    code fence or surrounded by prose; we extract the outermost {...} object.

Error kinds (recorded per attempt, counted by the evaluation):
  empty_response  no text (blocked, or the token limit was hit before any output)
  no_json         no {...} object in the text
  invalid_json    an object was found but is not valid JSON (often truncated output)
  schema_error    valid JSON that breaks the GroundedAnswer schema (missing field, wrong value,
                  answered without claims, claim without citation)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pydantic import ValidationError

from contract_review.generation.schemas import GroundedAnswer

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class ParseResult:
    output: GroundedAnswer | None
    error: str | None = None
    error_kind: str | None = None


def extract_json_object(text: str) -> str | None:
    """The JSON object in `text`: a fenced block if present, else the outermost {...} span."""
    fenced = _FENCE.search(text)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start < 0:
        return None
    end = text.rfind("}")
    if end <= start:
        return text[start:]  # opened but never closed: truncated output, reported as invalid_json
    return text[start : end + 1]


def parse_answer(text: str | None) -> ParseResult:
    if text is None or not text.strip():
        return ParseResult(None, "the model returned no text", "empty_response")
    candidate = extract_json_object(text)
    if candidate is None:
        return ParseResult(None, "no JSON object in the reply", "no_json")
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as error:
        return ParseResult(None, f"invalid JSON: {error.msg} at position {error.pos}", "invalid_json")
    if not isinstance(data, dict):
        return ParseResult(None, "the JSON value is not an object", "schema_error")
    try:
        return ParseResult(GroundedAnswer.model_validate(data))
    except ValidationError as error:
        messages = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'answer'}: {e['msg']}" for e in error.errors()[:5])
        return ParseResult(None, f"schema validation failed: {messages}", "schema_error")
