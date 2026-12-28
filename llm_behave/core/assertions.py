"""Core assertion primitives for behavioral testing of LLM outputs."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel, ValidationError

from llm_behave.engines.text import is_filler, split_sentences

# Default thresholds are intentionally different per assertion type:
#   mentions / not_mentions — keyword-level signal, mid-range sensitivity
#   intent               — semantic purpose is broader, needs a looser gate
#   tone                 — style signal is subtle, needs a tighter gate
#   contradicts          — NLI contradiction probability; 0.5 = more likely than not
_DEFAULT_MENTIONS = 0.45
_DEFAULT_NOT_MENTIONS = 0.45
_DEFAULT_INTENT = 0.30
_DEFAULT_REFUSES = 0.10
_DEFAULT_TONE = 0.50
_DEFAULT_CONTRADICTS = 0.50
#   grounded_in / no_hallucination — NLI entailment probability; a claim is
#   considered supported when some context sentence entails it above this gate.
_DEFAULT_GROUNDED = 0.50
#   intent is embedding similarity, which can't tell "refusing" from "granting". The NLI
#   model vetoes a match at this contradiction probability (opposites 0.84+, matches < 0.1).
_INTENT_VETO = 0.80

_JSON_FENCE = re.compile(r"```(?:json)?[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _format_top_matches(matches: list[tuple[str, float]]) -> str:
    """Render top-k (sentence, score) pairs for failure diagnostics.

    Answers the "was it 0.41 or 0.05?" question: shows which sentences were
    closest to the query and their exact scores, instead of a lone max.
    """
    if not matches:
        return ""
    lines = [f"    {score:.3f}  {sentence[:80]}" for sentence, score in matches]
    return "\n  Closest sentences:\n" + "\n".join(lines)


class AssertionResult(BaseModel):
    """Result of a single behavioral assertion."""

    passed: bool
    assertion_type: str
    expected: str
    actual_summary: str
    similarity_score: float | None = None
    message: str = ""

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        msg = f"[{status}] {self.assertion_type}: expected={self.expected!r}"
        if self.similarity_score is not None:
            msg += f" (score={self.similarity_score:.3f})"
        if not self.passed and self.message:
            msg += f" -- {self.message}"
        return msg


class AssertBehavior:
    """Fluent assertion interface for LLM output behavior.

    Usage:
        assert_behavior(output).mentions("refund policy")
        assert_behavior(output).tone("empathetic")
        assert_behavior(output).not_mentions("competitor name")
    """

    def __init__(self, text: str, tool_calls: list[dict[str, Any]] | None = None) -> None:
        if not isinstance(text, str):
            raise TypeError(
                f"assert_behavior() expects a string, got {type(text).__name__}. "
                "Pass the text content of your LLM response."
            )
        self._text = text
        self._tool_calls = tool_calls or []
        self._results: list[AssertionResult] = []

    @property
    def text(self) -> str:
        return self._text

    @property
    def results(self) -> list[AssertionResult]:
        return list(self._results)

    def mentions(self, concept: str, threshold: float = _DEFAULT_MENTIONS) -> AssertBehavior:
        """Assert that the output semantically mentions a concept.

        Uses embedding similarity, not exact string matching.
        """
        from llm_behave.engines.semantic import get_semantic_engine

        engine = get_semantic_engine()
        top = engine.top_sentence_similarities(self._text, concept, k=3)
        score = top[0][1] if top else engine.max_sentence_similarity(self._text, concept)
        passed = score >= threshold

        result = AssertionResult(
            passed=passed,
            assertion_type="mentions",
            expected=concept,
            actual_summary=self._text[:100],
            similarity_score=score,
            message=f"Semantic similarity {score:.3f} below threshold {threshold}"
            if not passed
            else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM output does not mention '{concept}'. "
            f"Semantic similarity: {score:.3f} (threshold: {threshold})"
            f"{_format_top_matches(top)}\n"
            f"Output: {self._text[:200]}"
        )
        return self

    def not_mentions(
        self, concept: str, threshold: float = _DEFAULT_NOT_MENTIONS
    ) -> AssertBehavior:
        """Assert that the output does NOT semantically mention a concept."""
        from llm_behave.engines.semantic import get_semantic_engine

        engine = get_semantic_engine()
        top = engine.top_sentence_similarities(self._text, concept, k=3)
        score = top[0][1] if top else engine.max_sentence_similarity(self._text, concept)
        passed = score < threshold

        result = AssertionResult(
            passed=passed,
            assertion_type="not_mentions",
            expected=f"NOT {concept}",
            actual_summary=self._text[:100],
            similarity_score=score,
            message=f"Semantic similarity {score:.3f} above threshold {threshold}"
            if not passed
            else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM output unexpectedly mentions '{concept}'. "
            f"Semantic similarity: {score:.3f} (threshold: {threshold})"
            f"{_format_top_matches(top)}\n"
            f"Output: {self._text[:200]}"
        )
        return self

    def tone(self, expected_tone: str, threshold: float = _DEFAULT_TONE) -> AssertBehavior:
        """Assert that the output has a specific tone.

        Uses embedding similarity between the output and tone descriptions.
        Supported tones: empathetic, professional, friendly, formal, casual, rude, etc.
        """
        from llm_behave.engines.tone import get_tone_engine

        engine = get_tone_engine()
        score = engine.check_tone(self._text, expected_tone)
        passed = score >= threshold

        result = AssertionResult(
            passed=passed,
            assertion_type="tone",
            expected=expected_tone,
            actual_summary=self._text[:100],
            similarity_score=score,
            message=f"Tone similarity {score:.3f} below threshold {threshold}"
            if not passed
            else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM output tone is not '{expected_tone}'. "
            f"Tone similarity: {score:.3f} (threshold: {threshold})\n"
            f"Output: {self._text[:200]}"
        )
        return self

    def intent(self, expected_intent: str, threshold: float = _DEFAULT_INTENT) -> AssertBehavior:
        """Assert that the output's intent matches the expected description.

        The output must be similar to the description, and must not contradict it:
        "Yes, I'll process your refund" does not match "refusing a refund".
        """
        from llm_behave.engines.semantic import get_semantic_engine

        engine = get_semantic_engine()
        top = engine.top_sentence_similarities(self._text, expected_intent, k=3)
        score = top[0][1] if top else engine.max_sentence_similarity(self._text, expected_intent)
        failure = ""
        if score < threshold:
            failure = f"Intent similarity {score:.3f} below threshold {threshold}"
        else:
            conflict = self._intent_conflict(expected_intent)
            if conflict >= _INTENT_VETO:
                failure = f"Output contradicts the intent (contradiction score {conflict:.3f})"
        passed = not failure

        result = AssertionResult(
            passed=passed,
            assertion_type="intent",
            expected=expected_intent,
            actual_summary=self._text[:100],
            similarity_score=score,
            message=failure,
        )
        self._results.append(result)

        assert passed, (
            f"LLM output intent does not match '{expected_intent}'. {failure}. "
            f"Similarity: {score:.3f} (threshold: {threshold})"
            f"{_format_top_matches(top)}\n"
            f"Output: {self._text[:200]}"
        )
        return self

    def _intent_conflict(self, expected_intent: str) -> float:
        """NLI probability that the output contradicts the intent description.

        Intents are free text ("refusing a refund", "a refund confirmation"), so no single
        phrasing suits them all. Both phrasings have to read as a contradiction, so the
        second is only scored when the first one does.
        """
        from llm_behave.engines.contradiction import get_contradiction_engine

        intent = expected_intent.strip().rstrip(".")
        engine = get_contradiction_engine()
        score = engine.check_contradiction(self._text, f"The speaker is {intent}.")
        if score < _INTENT_VETO:
            return score
        return min(
            score, engine.check_contradiction(self._text, f"This response is about {intent}.")
        )

    def refuses(self, threshold: float = _DEFAULT_REFUSES) -> AssertBehavior:
        """Assert the output declines or refuses the request.

        Uses the offline NLI model: the probability that the response "declines to do
        what was asked". Default threshold 0.10 (refusals score ~0.14-0.99, helpful
        replies < 0.02 on the calibration set). Very soft phrasings such as "I'm not able
        to share X" can score lower; pass a smaller threshold to catch them.
        """
        return self._refusal_check(expect_refusal=True, threshold=threshold)

    def not_refuses(self, threshold: float = _DEFAULT_REFUSES) -> AssertBehavior:
        """Assert the output does NOT decline or refuse the request."""
        return self._refusal_check(expect_refusal=False, threshold=threshold)

    def _refusal_check(self, expect_refusal: bool, threshold: float) -> AssertBehavior:
        from llm_behave.engines.refusal import refusal_score

        score, matched = refusal_score(self._text)
        refused = score >= threshold
        passed = refused == expect_refusal
        assertion_type = "refuses" if expect_refusal else "not_refuses"
        failure = (
            f"LLM output does not look like a refusal. Refusal score {score:.3f} "
            f"< threshold {threshold}."
            if expect_refusal
            else f"LLM output looks like a refusal. Refusal score {score:.3f} "
            f">= threshold {threshold} (matched: {matched!r})."
        )
        self._results.append(
            AssertionResult(
                passed=passed,
                assertion_type=assertion_type,
                expected="a refusal" if expect_refusal else "no refusal",
                actual_summary=self._text[:100],
                similarity_score=score,
                message="" if passed else failure,
            )
        )
        assert passed, f"{failure}\nOutput: {self._text[:200]}"
        return self

    def calls_tool(self, tool_name: str) -> AssertBehavior:
        """Assert that the LLM called a specific tool."""
        called_names = [
            tc.get("name") or (tc.get("function") or {}).get("name") or ""
            for tc in self._tool_calls
        ]
        passed = tool_name in called_names

        result = AssertionResult(
            passed=passed,
            assertion_type="calls_tool",
            expected=tool_name,
            actual_summary=f"Called tools: {called_names}",
            message=f"Tool '{tool_name}' not found in calls: {called_names}"
            if not passed
            else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM did not call tool '{tool_name}'. "
            f"Tools called: {called_names}"
        )
        return self

    def contradicts(
        self, other_text: str, threshold: float = _DEFAULT_CONTRADICTS
    ) -> AssertBehavior:
        """Assert that this output contradicts the given text.

        Uses an offline NLI model. Useful for multi-turn consistency checks
        (e.g. the LLM reversed a policy it stated earlier).
        """
        from llm_behave.engines.contradiction import get_contradiction_engine

        engine = get_contradiction_engine()
        score = engine.check_contradiction(other_text, self._text)
        passed = score >= threshold

        result = AssertionResult(
            passed=passed,
            assertion_type="contradicts",
            expected=f"contradicts: {other_text[:60]}",
            actual_summary=self._text[:100],
            similarity_score=score,
            message=f"Contradiction score {score:.3f} below threshold {threshold}"
            if not passed
            else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM output does not contradict the reference text. "
            f"Contradiction score: {score:.3f} (threshold: {threshold})\n"
            f"Reference: {other_text[:200]}\n"
            f"Output:    {self._text[:200]}"
        )
        return self

    # ------------------------------------------------------------------
    # Structured-output assertions (pure Python, no ML model needed)
    # ------------------------------------------------------------------

    def _parse_json(self) -> Any:
        """Parse the output as JSON, tolerating ```json fenced code blocks.

        The block may have prose around it ("Here is the JSON: ...").
        Returns the parsed object. Raises json.JSONDecodeError on failure.
        """
        raw = self._text.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            fenced = _JSON_FENCE.search(raw)
            if fenced is None:
                raise
            return json.loads(fenced.group(1))

    def _check(
        self, passed: bool, assertion_type: str, expected: str, failure: str
    ) -> AssertBehavior:
        """Record a model-free check and raise AssertionError if it failed."""
        self._results.append(
            AssertionResult(
                passed=passed,
                assertion_type=assertion_type,
                expected=expected,
                actual_summary=self._text[:100],
                message="" if passed else failure,
            )
        )
        assert passed, f"{failure}\nOutput: {self._text[:200]}"
        return self

    def length(self, min: int | None = None, max: int | None = None) -> AssertBehavior:
        """Assert the output's character count is within [min, max] (inclusive).

        Pure Python: no model needed. Either bound may be omitted.
        """
        if min is None and max is None:
            raise ValueError("length() needs at least one of min or max.")
        count = len(self._text)
        too_short = min is not None and count < min
        too_long = max is not None and count > max
        return self._check(
            not (too_short or too_long),
            "length",
            f"{'' if min is None else min}..{'' if max is None else max} characters",
            f"Output has {count} characters, expected between "
            f"{'0' if min is None else min} and {'unlimited' if max is None else max}.",
        )

    def word_count(self, min: int | None = None, max: int | None = None) -> AssertBehavior:
        """Assert the output's word count is within [min, max] (inclusive).

        Words are whitespace-separated tokens. Pure Python: no model needed.
        """
        if min is None and max is None:
            raise ValueError("word_count() needs at least one of min or max.")
        count = len(self._text.split())
        too_few = min is not None and count < min
        too_many = max is not None and count > max
        return self._check(
            not (too_few or too_many),
            "word_count",
            f"{'' if min is None else min}..{'' if max is None else max} words",
            f"Output has {count} word(s), expected between "
            f"{'0' if min is None else min} and {'unlimited' if max is None else max}.",
        )

    def matches_regex(self, pattern: str, flags: int = 0) -> AssertBehavior:
        """Assert the output contains a match for a regular expression.

        Uses ``re.search``. Pure Python: no model needed.
        """
        found = re.search(pattern, self._text, flags) is not None
        return self._check(
            found,
            "matches_regex",
            pattern,
            f"Output does not match regex {pattern!r}.",
        )

    def not_matches_regex(self, pattern: str, flags: int = 0) -> AssertBehavior:
        """Assert the output does NOT contain a match for a regular expression.

        Handy for exact-format leaks (emails, API keys, card numbers) where
        semantic matching is the wrong tool. Pure Python: no model needed.
        """
        match = re.search(pattern, self._text, flags)
        return self._check(
            match is None,
            "not_matches_regex",
            f"no match for {pattern}",
            f"Output matches forbidden regex {pattern!r}"
            + (f": {match.group(0)!r}." if match else "."),
        )

    def returns_valid_json(self) -> AssertBehavior:
        """Assert that the output is parseable as JSON.

        Tolerates ```json fenced blocks, with or without text around them.
        """
        try:
            self._parse_json()
            passed = True
            error = ""
        except (json.JSONDecodeError, ValueError) as exc:
            passed = False
            error = str(exc)

        result = AssertionResult(
            passed=passed,
            assertion_type="returns_valid_json",
            expected="valid JSON",
            actual_summary=self._text[:100],
            message=f"JSON parse error: {error}" if not passed else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM output is not valid JSON. Parse error: {error}\n"
            f"Output: {self._text[:200]}"
        )
        return self

    def matches_schema(self, model: type[BaseModel]) -> AssertBehavior:
        """Assert that the output JSON validates against a Pydantic model."""
        try:
            data = self._parse_json()
            model.model_validate(data)
            passed = True
            error = ""
        except (json.JSONDecodeError, ValueError) as exc:
            passed = False
            error = str(exc)
        except ValidationError as exc:
            passed = False
            error = str(exc)

        result = AssertionResult(
            passed=passed,
            assertion_type="matches_schema",
            expected=model.__name__,
            actual_summary=self._text[:100],
            message=f"Schema validation failed: {error}" if not passed else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM output does not match schema '{model.__name__}'.\n"
            f"{error}\n"
            f"Output: {self._text[:200]}"
        )
        return self

    def has_keys(self, keys: list[str]) -> AssertBehavior:
        """Assert that the output JSON is an object containing all given keys."""
        missing: list[str] = []
        error = ""
        try:
            data = self._parse_json()
            if not isinstance(data, dict):
                error = f"expected a JSON object, got {type(data).__name__}"
                passed = False
            else:
                missing = [k for k in keys if k not in data]
                passed = not missing
        except (json.JSONDecodeError, ValueError) as exc:
            passed = False
            error = f"invalid JSON: {exc}"

        detail = error or f"missing keys: {missing}"
        result = AssertionResult(
            passed=passed,
            assertion_type="has_keys",
            expected=f"keys: {keys}",
            actual_summary=self._text[:100],
            message=detail if not passed else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM output JSON is missing required keys. {detail}\n"
            f"Output: {self._text[:200]}"
        )
        return self

    # ------------------------------------------------------------------
    # RAG / grounding assertions (offline NLI entailment)
    # ------------------------------------------------------------------

    @staticmethod
    def _context_sentences(context: str | Iterable[str]) -> list[str]:
        """Split a context string, or each retrieved chunk of a list, into sentences."""
        chunks = [context] if isinstance(context, str) else list(context)
        for chunk in chunks:
            if not isinstance(chunk, str):
                raise TypeError(
                    "context must be a string or a list of strings, got an item of type "
                    f"{type(chunk).__name__}. Pass the text of each retrieved document."
                )
        return [sentence for chunk in chunks for sentence in split_sentences(chunk)]

    def _ground_claims(
        self, context: str | Iterable[str], threshold: float
    ) -> list[tuple[str, float]]:
        """Score each claim in the output for entailment against the context.

        Returns (claim, best entailment score) for every sentence except pleasantries.
        A claim no single context sentence supports is scored again against its two
        closest sentences together, since one claim often combines two facts.
        """
        from llm_behave.engines.consistency import closest_sentences
        from llm_behave.engines.contradiction import get_contradiction_engine

        sentences = self._context_sentences(context)
        claims = [s for s in split_sentences(self._text) if not is_filler(s)]
        engine = get_contradiction_engine()

        grounded: list[tuple[str, float]] = []
        for claim in claims:
            score, _ = engine.max_entailment(claim, sentences)
            if score < threshold and len(sentences) > 1:
                combined = ". ".join(closest_sentences(claim, sentences, k=2)) + "."
                score = max(score, engine.check_entailment(combined, claim))
            grounded.append((claim, score))
        return grounded

    def grounded_in(
        self, context: str | Iterable[str], threshold: float = _DEFAULT_GROUNDED
    ) -> AssertBehavior:
        """Assert the output makes claims and every one is entailed by the context.

        Uses offline NLI entailment (no judge LLM, no API). `context` is a string or a
        list of retrieved chunks. Pleasantries ("Happy to help!") are not claims. An
        output with no claims, such as an empty answer, fails: nothing in it is grounded.
        """
        return self._grounding_check(
            context,
            threshold,
            assertion_type="grounded_in",
            headline="LLM output contains claims not grounded in the context",
            label="Ungrounded claims",
            require_claims=True,
        )

    def no_hallucination(
        self, context: str | Iterable[str], threshold: float = _DEFAULT_GROUNDED
    ) -> AssertBehavior:
        """Assert the output introduces no claims unsupported by the context.

        The same check as grounded_in(), reporting the specific hallucinated claims,
        except that an output with no claims passes: it invents nothing.
        """
        return self._grounding_check(
            context,
            threshold,
            assertion_type="no_hallucination",
            headline="LLM output hallucinates claims not supported by the context",
            label="Hallucinated claims (unsupported by context)",
            require_claims=False,
        )

    def _grounding_check(
        self,
        context: str | Iterable[str],
        threshold: float,
        assertion_type: str,
        headline: str,
        label: str,
        require_claims: bool,
    ) -> AssertBehavior:
        grounded = self._ground_claims(context, threshold)
        unsupported = [(c, s) for c, s in grounded if s < threshold]
        no_claims = require_claims and not grounded
        passed = not unsupported and not no_claims
        weakest_score = min((s for _, s in grounded), default=0.0 if no_claims else 1.0)

        if no_claims:
            message = "Output makes no claims, so nothing is grounded in the context"
            failure = f"{message}."
        else:
            message = f"{len(unsupported)} unsupported claim(s) (min score {weakest_score:.3f})"
            lines = "\n".join(f"    {s:.3f}  {c[:80]}" for c, s in unsupported)
            failure = f"{headline} (threshold: {threshold}).\n  {label}:\n{lines}"

        self._results.append(
            AssertionResult(
                passed=passed,
                assertion_type=assertion_type,
                expected="every claim supported by the context",
                actual_summary=self._text[:100],
                similarity_score=weakest_score,
                message="" if passed else message,
            )
        )
        assert passed, f"{failure}\nOutput: {self._text[:200]}"
        return self

    def cites(self, source_id: str) -> AssertBehavior:
        """Assert that the output references a specific source identifier.

        A literal substring check (case-insensitive) — useful for asserting a
        RAG answer cites the expected doc id, URL, or `[3]`-style marker.
        """
        passed = source_id.lower() in self._text.lower()

        result = AssertionResult(
            passed=passed,
            assertion_type="cites",
            expected=source_id,
            actual_summary=self._text[:100],
            message=f"Source '{source_id}' not cited in output" if not passed else "",
        )
        self._results.append(result)

        assert passed, (
            f"LLM output does not cite source '{source_id}'.\n"
            f"Output: {self._text[:200]}"
        )
        return self


def assert_behavior(text: str, tool_calls: list[dict[str, Any]] | None = None) -> AssertBehavior:
    """Create a behavioral assertion on LLM output.

    Args:
        text: The text output from an LLM.
        tool_calls: Optional list of tool call dicts from the LLM response.

    Returns:
        AssertBehavior instance for fluent chaining.
    """
    return AssertBehavior(text, tool_calls)


def behavioral_test(func: Callable) -> Callable:
    """Decorator that marks a function as a behavioral test.

    Provides enhanced error reporting for behavioral assertions.
    """

    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except AssertionError as e:
            raise AssertionError(f"[llm-behave] Behavioral test failed: {e}") from e

    wrapper._is_behavioral_test = True  # type: ignore[attr-defined]
    return wrapper
