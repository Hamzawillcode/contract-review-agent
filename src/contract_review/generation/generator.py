"""The grounded generator.

    generator = GroundedGenerator(client, settings)
    result = generator.generate(GeneratorInput(question=..., evidence=chunks))
    result.final_output          # GroundedAnswer (after the verification policy) or None
    result.final_verification    # which quotes were verified
    result.attempts              # every model call: original answer, revisions

Pipeline for one question (each step is a separate function, so each can be tested alone):

    prepare_context -> build prompt -> LLM call -> parse -> verify
        -> [reflection: identify problems -> revise with the SAME evidence -> parse -> verify]  (bounded)
        -> choose final attempt -> verification policy (report | enforce)

Reflection is bounded twice: by reflection.max_revisions from the config, and by the hard
ceiling settings.MAX_REVISIONS_LIMIT. Every attempt is kept, so the original and the revised
answers can be compared.
"""

from __future__ import annotations

import json
import time

from contract_review.generation.context import PreparedContext, prepare_context
from contract_review.generation.llm import LLMClient, LLMError, LLMRequest, QuotaExhaustedError
from contract_review.generation.parsing import parse_answer
from contract_review.generation.prompts import CRITIQUE, REVISE, build_user, get_prompt, system_text
from contract_review.generation.schemas import (
    Attempt,
    GenerationResult,
    GeneratorInput,
    GroundedAnswer,
    LLMUsage,
)
from contract_review.generation.settings import MAX_REVISIONS_LIMIT, GenerationSettings
from contract_review.generation.verification import enforce, verify

NO_PROBLEMS = "NO PROBLEMS"
NO_EVIDENCE_ANSWER = GroundedAnswer(
    answerability="insufficient_evidence",
    short_answer=None,
    answer="No contract excerpts were supplied, so the question cannot be answered.",
    claims=[],
    uncertainty=None,
)


class GroundedGenerator:
    def __init__(self, client: LLMClient, settings: GenerationSettings) -> None:
        self.client = client
        self.settings = settings
        self.prompt = get_prompt(settings.generator.prompt_version)

    # ------------------------------------------------------------------ requests
    def _request(self, system: str, user: str, structured: bool) -> LLMRequest:
        llm = self.settings.llm
        return LLMRequest(
            model=llm.model,
            system=system,
            user=user,
            temperature=llm.temperature,
            max_output_tokens=llm.max_output_tokens,
            response_schema=GroundedAnswer if structured else None,
            thinking_budget=None if llm.thinking_level else llm.thinking_budget,
            thinking_level=llm.thinking_level,
            seed=llm.seed,
        )

    def build_messages(self, question: str, prepared: PreparedContext) -> tuple[str, str]:
        """(system prompt, user prompt) for the first generation."""
        mode = self.settings.generator.output_mode
        return system_text(self.prompt, mode), build_user(self.prompt, question, prepared.block, len(prepared.labels))

    def _attempt(self, index: int, kind: str, system: str, user: str, prepared: PreparedContext) -> Attempt:
        structured = self.settings.generator.output_mode == "schema"
        response = self.client.generate(self._request(system, user, structured))
        parsed = parse_answer(response.text)
        verification = None
        verify_seconds = 0.0
        if parsed.output is not None:
            started = time.perf_counter()
            verification = verify(parsed.output, prepared.chunks)
            verify_seconds = time.perf_counter() - started
        return Attempt(
            index=index,
            kind=kind,
            raw_text=response.text,
            output=parsed.output,
            parse_error=parsed.error,
            parse_error_kind=parsed.error_kind,
            verification=verification,
            usage=response.usage,
            llm_seconds=response.seconds,
            verify_seconds=verify_seconds,
            finish_reason=response.finish_reason,
            model_version=response.model_version,
            cached=response.cached,
        )

    # ------------------------------------------------------------------ reflection
    @staticmethod
    def _previous_text(attempt: Attempt) -> str:
        if attempt.output is not None:
            return json.dumps(attempt.output.model_dump(), indent=1, ensure_ascii=False)
        return (attempt.raw_text or "")[:6000]

    @staticmethod
    def _code_problems(attempt: Attempt) -> list[str]:
        if attempt.output is None:
            return [f"Your reply could not be used ({attempt.parse_error}). Return one valid JSON object with all required fields."]
        return attempt.verification.problems() if attempt.verification else []

    def _critique(self, question: str, prepared: PreparedContext, attempt: Attempt) -> tuple[str, LLMUsage, float, bool]:
        user = build_user(CRITIQUE, question, prepared.block, len(prepared.labels), previous=self._previous_text(attempt))
        response = self.client.generate(self._request(CRITIQUE.system, user, structured=False))
        return (response.text or "").strip(), response.usage, response.seconds, response.cached

    def _reflect(self, question: str, prepared: PreparedContext, attempts: list[Attempt]) -> None:
        mode = self.settings.reflection.mode
        limit = min(self.settings.reflection.max_revisions, MAX_REVISIONS_LIMIT)
        revisions = 0
        while revisions < limit:
            current = attempts[-1]
            problems = self._code_problems(current)
            critique_text = None
            extra_usage, extra_seconds, extra_cached = LLMUsage(), 0.0, False
            if mode == "verifier":
                if not problems:
                    return
            elif mode == "critique":
                if current.output is not None:
                    critique_text, extra_usage, extra_seconds, extra_cached = self._critique(question, prepared, current)
                    if critique_text.upper().startswith(NO_PROBLEMS) and not problems:
                        current.critique = critique_text
                        current.usage = current.usage.add(extra_usage)
                        current.critique_seconds += extra_seconds
                        return
                    problems = problems + [line.strip("-• ").strip() for line in critique_text.splitlines() if line.strip()]
            else:
                return
            user = build_user(
                REVISE,
                question,
                prepared.block,
                len(prepared.labels),
                previous=self._previous_text(current),
                problems="\n".join(f"- {p}" for p in problems),
            )
            system = system_text(REVISE, self.settings.generator.output_mode)
            attempt = self._attempt(len(attempts), "revise", system, user, prepared)
            if critique_text is not None:
                attempt.critique = critique_text
                attempt.usage = attempt.usage.add(extra_usage)
                attempt.critique_seconds += extra_seconds
                attempt.cached = attempt.cached and extra_cached
            attempts.append(attempt)
            revisions += 1

    # ------------------------------------------------------------------ selection
    @staticmethod
    def choose_final(attempts: list[Attempt]) -> int | None:
        """Latest attempt that parsed and passed verification; otherwise the parsed attempt with the
        fewest failed citations (latest on ties); None if nothing parsed."""
        parsed = [a for a in attempts if a.output is not None]
        if not parsed:
            return None
        passed = [a for a in parsed if a.verification is not None and a.verification.passed]
        if passed:
            return passed[-1].index
        def failures(a: Attempt) -> tuple[int, int]:
            v = a.verification
            failed = (v.n_citations - v.n_verified + len(v.structural_problems)) if v else 10**6
            return (failed, -a.index)
        return min(parsed, key=failures).index

    # ------------------------------------------------------------------ main entry
    def generate(self, item: GeneratorInput) -> GenerationResult:
        started = time.perf_counter()
        prepared = prepare_context(item.evidence, self.settings.context)
        context_seconds = time.perf_counter() - started
        common = dict(
            request_id=item.request_id,
            question=item.question,
            evidence_ids=prepared.labels,
            dropped_chunk_ids=prepared.dropped,
            settings_fingerprint=self.settings.fingerprint(),
            prompt_version=self.prompt.version,
        )
        if not prepared.labels:
            return GenerationResult(
                **common,
                attempts=[],
                final_index=None,
                final_output=NO_EVIDENCE_ANSWER,
                final_verification=None,
                enforcement=["no evidence supplied: answered insufficient_evidence without a model call"],
                usage=LLMUsage(),
                seconds={"context": context_seconds, "generation": 0.0, "verification": 0.0, "reflection": 0.0, "total": context_seconds, "wall": time.perf_counter() - started},
            )

        system, user = self.build_messages(item.question, prepared)
        attempts: list[Attempt] = []
        error = None
        try:
            attempts.append(self._attempt(0, "generate", system, user, prepared))
            if self.settings.reflection.mode != "off":
                self._reflect(item.question, prepared, attempts)
        except QuotaExhaustedError:
            raise
        except LLMError as exc:
            error = str(exc)

        final_index = self.choose_final(attempts)
        final_output = attempts[final_index].output if final_index is not None else None
        final_verification = attempts[final_index].verification if final_index is not None else None
        notes: list[str] = []
        if final_output is not None and self.settings.generator.verification_policy == "enforce":
            final_output, notes = enforce(final_output, final_verification, prepared.chunks)
            final_verification = verify(final_output, prepared.chunks)

        usage = LLMUsage()
        for attempt in attempts:
            usage = usage.add(attempt.usage)
        generation = attempts[0].llm_seconds if attempts else 0.0
        reflection = sum(a.llm_seconds for a in attempts[1:]) + sum(a.critique_seconds for a in attempts)
        verification = sum(a.verify_seconds for a in attempts)
        return GenerationResult(
            **common,
            attempts=attempts,
            final_index=final_index,
            final_output=final_output,
            final_verification=final_verification,
            enforcement=notes,
            usage=usage,
            seconds={
                "context": context_seconds,
                "generation": generation,
                "verification": verification,
                "reflection": reflection,
                "total": context_seconds + generation + verification + reflection,
                "wall": time.perf_counter() - started,
            },
            error=error,
        )
