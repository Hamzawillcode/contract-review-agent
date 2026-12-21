"""Token counting for chunk-size limits.

Chunk size is measured in the EMBEDDING MODEL'S tokens, because that is the
limit that matters: bge-base-en-v1.5 (like the MiniLM cross-encoder) reads at
most 512 WordPiece tokens and silently truncates anything longer.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol


class TokenCounter(Protocol):
    name: str

    def count_many(self, texts: Sequence[str]) -> list[int]: ...

    def count(self, text: str) -> int: ...


class WhitespaceTokenCounter:
    """Counts whitespace-separated words. Fast and predictable; used in unit tests."""

    name = "whitespace"

    def count_many(self, texts: Sequence[str]) -> list[int]:
        return [len(text.split()) for text in texts]

    def count(self, text: str) -> int:
        return len(text.split())


class HuggingFaceTokenCounter:
    """Exact counts with the model's own tokenizer (WordPiece for BERT-family models)."""

    def __init__(self, model_name: str, revision: str | None = None) -> None:
        from transformers import AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        # We only COUNT tokens; raise the limit so long texts do not trigger the
        # ">512 tokens" warning. Truncation still happens inside the model itself.
        self._tokenizer.model_max_length = 1_000_000_000
        self.name = f"hf:{model_name}@{(revision or 'main')[:12]}"

    def count_many(self, texts: Sequence[str]) -> list[int]:
        if not texts:
            return []
        encoded = self._tokenizer(
            list(texts), add_special_tokens=False, return_attention_mask=False, return_token_type_ids=False
        )
        return [len(ids) for ids in encoded["input_ids"]]

    def count(self, text: str) -> int:
        return self.count_many([text])[0]


def make_token_counter(kind: str, model_name: str, revision: str | None = None) -> TokenCounter:
    if kind == "whitespace":
        return WhitespaceTokenCounter()
    if kind == "embedding_model":
        return HuggingFaceTokenCounter(model_name, revision)
    raise ValueError(f"unknown token counter {kind!r}")
