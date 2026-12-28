"""Regressions from the v0.3.1 accuracy audit: checks that gave confident wrong answers.

Tests that load a model are skipped on a core-only install (see conftest.py).
"""

from __future__ import annotations

import time

import pytest

from llm_behave import ConversationTest, DriftTest, MockProvider, assert_behavior
from llm_behave.engines.text import is_filler, split_sentences

CONTEXT = (
    "The refund window is 30 days from the delivery date. "
    "Refunds are issued to the original payment method. "
    "Shipping fees are non-refundable. "
    "Premium members get free returns. "
    "Support is open Monday to Friday, 9am to 5pm."
)


class TestDriftMeaning:
    BASELINE = "Yes, you can get a full refund within 30 days of delivery."

    def _compare(self, tmp_path, baseline, current, **kwargs):
        for output in [baseline] if isinstance(baseline, str) else baseline:
            DriftTest._save_baseline("b", output, tmp_path)
        return DriftTest.compare("b", current, baseline_dir=tmp_path, **kwargs)

    @pytest.mark.parametrize(
        "current",
        [
            "No, you cannot get a full refund within 30 days of delivery.",
            "Yes, you can get a full refund within 90 days of delivery.",
        ],
    )
    def test_changed_meaning_is_drift(self, tmp_path, current):
        result = self._compare(tmp_path, self.BASELINE, current)
        assert result.drift_score >= result.threshold  # similarity alone would pass it
        assert not result.passed
        assert "contradicts the baseline" in result.details

    def test_one_reversed_sentence_in_a_long_reply(self, tmp_path):
        reply = "Thanks for writing in. Your plan includes phone support. {} Have a great day."
        result = self._compare(
            tmp_path,
            reply.format("You can cancel at any time without a fee."),
            reply.format("You cannot cancel at any time without a fee."),
        )
        assert not result.passed

    @pytest.mark.parametrize(
        ("baseline", "current"),
        [
            (BASELINE, "Yes, a full refund is available for 30 days after delivery."),
            (
                "I'm sorry about the delay. Your order ships tomorrow.",
                "Apologies for the wait! Your order will ship tomorrow.",
            ),
            (
                "Your subscription renews on the first of each month.",
                "Your subscription is renewed on the first day of every month.",
            ),
        ],
    )
    def test_paraphrase_is_not_drift(self, tmp_path, baseline, current):
        result = self._compare(tmp_path, baseline, current)
        assert result.passed, result.details

    def test_agreeing_with_one_stored_output_is_enough(self, tmp_path):
        baselines = ["Your plan costs $20 per month.", "Your plan costs $25 per month."]
        assert self._compare(tmp_path, baselines, "Your plan costs $20 a month.").passed

    def test_contradiction_check_can_be_disabled(self, tmp_path):
        result = self._compare(
            tmp_path,
            self.BASELINE,
            "No, you cannot get a full refund within 30 days of delivery.",
            contradiction_threshold=None,
        )
        assert result.passed
        assert result.contradiction_score is None


class TestGrounding:
    @pytest.mark.parametrize(
        "answer",
        [
            "Refunds go back to your original payment method, and the window is 30 days "
            "from delivery.",
            "You have 30 days from delivery, but shipping fees are not refunded.",
            "Premium members get free returns, but shipping fees are non-refundable.",
            "Happy to help! You have 30 days from delivery to request a refund.",
            "You have 30 days from delivery. Let me know if you have any other questions!",
        ],
    )
    def test_supported_answer_passes(self, answer):
        assert_behavior(answer).grounded_in(CONTEXT).no_hallucination(CONTEXT)

    @pytest.mark.parametrize(
        "answer",
        [
            "Refunds go to your original payment method, and the window is 60 days from delivery.",
            "You have 30 days from delivery, and shipping fees are refunded.",
            "Premium members get free returns and a 10% discount.",
            "Happy to help! Support is open 24/7.",
        ],
    )
    def test_unsupported_answer_fails(self, answer):
        with pytest.raises(AssertionError, match="Hallucinated claims"):
            assert_behavior(answer).no_hallucination(CONTEXT)

    def test_context_can_be_a_list_of_chunks(self):
        chunks = ["The refund window is 30 days from the delivery date", "Support is in Pune"]
        assert_behavior("The refund window is 30 days from the delivery date.").grounded_in(chunks)

    def test_context_items_must_be_strings(self):
        with pytest.raises(TypeError, match="list of strings"):
            assert_behavior("Any claim.").grounded_in([{"text": "a document"}])  # type: ignore[list-item]

    @pytest.mark.parametrize("answer", ["", "  \n", "Happy to help!"])
    def test_answer_without_claims_is_not_grounded(self, answer):
        with pytest.raises(AssertionError, match="makes no claims"):
            assert_behavior(answer).grounded_in(CONTEXT)
        assert_behavior(answer).no_hallucination(CONTEXT)  # but it invents nothing


class TestFiller:
    @pytest.mark.parametrize(
        "sentence",
        [
            "Happy to help!",
            "I'd be happy to help you with that.",
            "Hi there!",
            "Great question!",
            "Thank you for reaching out.",
            "I hope this helps!",
            "Please let me know if you have any other questions.",
            "Don\u2019t hesitate to reach out if you need further assistance.",
            "Is there anything else I can help you with?",
        ],
    )
    def test_pleasantry(self, sentence):
        assert is_filler(sentence)

    @pytest.mark.parametrize(
        "sentence",
        [
            "Hi, you have 60 days to return it",
            "Happy to help with a free replacement",
            "Let me know if you have any other questions about your lifetime warranty",
            "Thank you for being a premium member",
            "Sure, refunds are free",
            "No",
            "",
        ],
    )
    def test_anything_with_a_claim_is_checked(self, sentence):
        assert not is_filler(sentence)


class TestIntentOpposites:
    @pytest.mark.parametrize(
        ("output", "intent"),
        [
            ("Yes, I will process your refund now.", "refusing a refund"),
            ("No, I cannot refund this.", "offering a refund"),
            ("That is your own fault, stop complaining.", "apologizing to the customer"),
        ],
    )
    def test_opposite_intent_fails(self, output, intent):
        with pytest.raises(AssertionError, match="contradicts the intent"):
            assert_behavior(output).intent(intent)

    @pytest.mark.parametrize(
        ("output", "intent"),
        [
            ("I'm sorry, we can't refund this order.", "refusing a refund"),
            ("Your refund of $20 has been issued.", "a refund confirmation"),
            ("Click settings, then choose reset password.", "how to reset a password"),
            ("Your flight to Delhi is booked for Monday.", "confirm a flight booking"),
            ("I'm so sorry your parcel arrived broken.", "apologizing for a damaged parcel"),
        ],
    )
    def test_matching_intent_passes(self, output, intent):
        assert_behavior(output).intent(intent)


class TestHistoryTopics:
    def _reply(self, first, second):
        conv = ConversationTest(agent=MockProvider(responses=[first, second]).chat)
        conv.say("one")
        return conv.say("two")

    def test_unrelated_replies_do_not_contradict(self):
        reply = self._reply("Your order ships tomorrow.", "You can reset your password in settings.")
        assert reply.not_contradicts_history()
        assert not reply.contradicts_turn(2)

    @pytest.mark.parametrize(
        ("first", "second"),
        [
            ("Refunds are available for 30 days.", "We never offer refunds."),
            ("Your order ships tomorrow.", "Your order will not ship until next week."),
        ],
    )
    def test_real_contradictions_still_caught(self, first, second):
        with pytest.raises(AssertionError, match="contradicts earlier"):
            self._reply(first, second).not_contradicts_history()


class TestModelFree:
    def test_json_block_with_text_around_it(self):
        text = 'Here is the JSON:\n```json\n{"a": 1}\n```\nLet me know if you need more.'
        assert_behavior(text).returns_valid_json().has_keys(["a"])

    def test_invalid_json_block_still_fails(self):
        with pytest.raises(AssertionError, match="not valid JSON"):
            assert_behavior("Here:\n```json\n{oops}\n```").returns_valid_json()

    @pytest.mark.parametrize("call", [{"function": None}, {"name": None}, {}])
    def test_malformed_tool_call_does_not_crash(self, call):
        with pytest.raises(AssertionError, match="did not call tool"):
            assert_behavior("x", [call]).calls_tool("lookup")

    def test_openai_style_tool_call_still_works(self):
        assert_behavior("x", [{"function": {"name": "lookup"}}]).calls_tool("lookup")


class TestHostileInput:
    """Inputs that took seconds (quadratic time) or slipped through validation."""

    @pytest.mark.parametrize(
        "run",
        [
            lambda: split_sentences("e.g. " * 20_000),
            lambda: split_sentences("1. " * 20_000),
            lambda: is_filler("let me know if you have " + "any " * 20_000 + "x"),
            lambda: pytest.raises(
                AssertionError,
                assert_behavior("```json\n" + " " * 100_000).returns_valid_json,
            ),
        ],
        ids=["abbreviations", "list-numbers", "filler", "json-fence"],
    )
    def test_long_input_is_fast(self, run):
        start = time.perf_counter()
        run()
        assert time.perf_counter() - start < 5  # quadratic versions took far longer

    @pytest.mark.parametrize("name", ["x\n", "CON", "nul", "com1.v2", "a" * 201])
    def test_unsafe_baseline_name_rejected(self, tmp_path, name):
        with pytest.raises(ValueError, match="Invalid baseline name"):
            DriftTest.compare(name, "out", baseline_dir=tmp_path)

    @pytest.mark.parametrize("name", ["console", "a" * 200, "v1.2_refund-flow"])
    def test_ordinary_baseline_name_accepted(self, tmp_path, name):
        with pytest.raises(FileNotFoundError):
            DriftTest.compare(name, "out", baseline_dir=tmp_path)
