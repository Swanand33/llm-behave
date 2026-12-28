# llm-behave

[![PyPI version](https://img.shields.io/pypi/v/llm-behave.svg)](https://pypi.org/project/llm-behave/)
[![Python versions](https://img.shields.io/pypi/pyversions/llm-behave.svg)](https://pypi.org/project/llm-behave/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](https://github.com/Swanand33/llm-behave/blob/main/LICENSE)
[![Downloads](https://img.shields.io/pypi/dm/llm-behave.svg)](https://pypistats.org/packages/llm-behave)
[![Tests](https://github.com/Swanand33/llm-behave/actions/workflows/test.yml/badge.svg)](https://github.com/Swanand33/llm-behave/actions/workflows/test.yml)

**Behavioral testing for LLM applications. A pytest plugin.**

No judge LLM. No API cost. Offline models. Works with any provider.

```python
def test_rag_answer():
    context = retriever.get_docs("refund policy")
    answer = my_rag_app("How long do I have to return something?")

    (assert_behavior(answer)
        .grounded_in(context)          # every claim entailed by context
        .no_hallucination(context)     # flags unsupported claims
        .tone("empathetic")
        .not_mentions("competitor"))
```

---

## Why llm-behave?

Most LLM testing tools either:
- Use another LLM to judge the output — Ragas, DeepEval, etc. need an API key and call a judge LLM (expensive, slow, circular)
- Only do exact string matching (misses semantic meaning)
- Don't support multi-turn conversations at all

**llm-behave** uses small offline transformer models (an 80MB embedding model plus an NLI model that is several hundred MB on first download, both CPU) to understand meaning — no API calls, no API key, no cost, and your text never leaves your machine. After the first download it [runs without internet](#running-offline). That includes RAG grounding and hallucination detection: `grounded_in()` / `no_hallucination()` check every claim against retrieved context using the same offline NLI model, no judge LLM required.

---

## Install

```bash
# Core (tool call assertions, structure tests — no ML deps)
pip install llm-behave

# Full (semantic assertions: mentions, tone, intent, drift)
pip install llm-behave[semantic]
```

---

## Features at a glance

| Feature | What it does |
|---|---|
| `grounded_in()` | Assert every claim is entailed by the retrieved context (offline RAG eval) |
| `no_hallucination()` | Assert the output adds no claims unsupported by the context |
| `cites()` | Assert the output references a given source id / URL / marker |
| `mentions()` | Semantic similarity — "money back" matches "refund" |
| `not_mentions()` | Assert a topic is NOT brought up |
| `tone()` | Detect empathetic / professional / rude / helpful etc. |
| `intent()` | Does the response intend to help? refuse? apologize? |
| `calls_tool()` | Assert which tool the LLM called |
| `contradicts()` | Assert the output contradicts a reference statement (NLI) |
| `refuses()` / `not_refuses()` | Assert the response declines (or does not decline) the request, using the offline NLI model |
| `not_contradicts_history()` | Assert the reply doesn't contradict anything the assistant said earlier in the conversation |
| `length()` / `word_count()` | Assert the output is within a character / word range (no model needed) |
| `matches_regex()` / `not_matches_regex()` | Assert an exact pattern is present / absent, e.g. no card numbers or emails (no model needed) |
| `returns_valid_json()` | Assert the output parses as JSON (tolerates ```json fences) |
| `matches_schema()` | Validate output JSON against a Pydantic model |
| `has_keys()` | Assert the output JSON object contains required keys |
| `ConversationTest` | Multi-turn testing with memory, contradiction detection |
| `DriftTest` | Save baseline behavior, detect regressions in CI |

---

## Usage

### Basic assertions

```python
from llm_behave import assert_behavior

output = my_llm("I want a refund")

# Semantic match — not exact string
assert_behavior(output).mentions("refund policy")

# Tone detection
assert_behavior(output).tone("empathetic")
assert_behavior(output).tone("professional", threshold=0.6)

# Intent
assert_behavior(output).intent("offering to help the customer")

# Negative assertions
assert_behavior(output).not_mentions("competitor")

# Fluent chaining
assert_behavior(output) \
    .mentions("refund") \
    .tone("empathetic") \
    .not_mentions("competitor")
```

When `mentions()`, `not_mentions()`, or `intent()` fail, the error shows the **top-3 closest sentences with their similarity scores** — so you can see whether it was a near-miss (0.41) or nowhere close (0.05), instead of guessing from a single number.

### Contradiction assertions

Assert that an output contradicts a previous statement — useful for detecting policy reversals across conversation turns.

```python
# Turn 1 said refunds are available. Does turn 3 contradict that?
assert_behavior(turn_3_response).contradicts("Refunds are always available within 30 days.")
```

### RAG / grounding assertions

Verify a RAG answer is actually supported by the retrieved context — fully offline, no judge LLM, no API cost. Uses the same NLI model as `contradicts()`.

```python
context = retriever.get_docs("refund policy")   # your retrieved chunks
answer = my_rag_app("How long do I have to return something?")

# Every claim in the answer must be entailed by the context
assert_behavior(answer).grounded_in(context)

# No claim may go beyond the context (catches hallucinations)
assert_behavior(answer).no_hallucination(context)

# The answer must cite the expected source
assert_behavior(answer).cites("doc-42")
```

`context` is a string or a list of retrieved chunks. Pleasantries such as "Happy to help!" are not treated as claims. An answer that makes no claims at all (for example an empty one) fails `grounded_in()` but passes `no_hallucination()`.

On failure, both list the specific unsupported sentences and their entailment scores.

### Structured-output assertions

For LLMs that emit JSON. Pure Python — no model download needed.

```python
from pydantic import BaseModel

class Order(BaseModel):
    order_id: str
    total: float
    shipped: bool

output = my_llm("Return the order as JSON")

assert_behavior(output).returns_valid_json()
assert_behavior(output).has_keys(["order_id", "total"])
assert_behavior(output).matches_schema(Order)
```

### Tool call assertions

```python
text, tool_calls = my_llm.chat_with_tools(messages, tools=my_tools)

assert_behavior(text, tool_calls) \
    .calls_tool("lookup_order") \
    .mentions("order")
```

### Multi-turn conversation testing

```python
from llm_behave import ConversationTest, MockProvider

conv = ConversationTest(agent=my_agent)

conv.say("Hi, my name is Alex")
conv.say("I placed order #5678 last week")
response = conv.say("When will it arrive?")

# Does it remember context from earlier turns?
assert response.recalls("order")
assert response.recalls("Alex")

# Did it reverse what it said in turn 2? (returns a bool -- wrap in assert)
assert not response.contradicts_turn(2)

# Is tone consistent across the whole conversation?
# (compares tone, not topic)
assert response.consistent_tone_across_turns()
```

### Drift detection (for CI)

Catch silent regressions when you update your model or prompts.

```python
from llm_behave import DriftTest

# Record a baseline. Each run of this function *adds* its output to the baseline
# (kept as a rolling window of the latest `max_outputs`, default 20).
@DriftTest.baseline(save_as="support_refund_flow")
def get_baseline_output():
    return my_llm("I need a refund")

# Every CI run: compare against baseline
result = DriftTest.compare("support_refund_flow", current_output)
assert result.passed, f"Behavior drift detected: {result.details}"
```

`compare()` fails when the output is no longer similar to the baseline, and also when it is similar but contradicts it: "you **cannot** get a refund" against "you can get a refund", or 90 days against 30. Pass `contradiction_threshold=None` to compare similarity only.

### Async agents

```python
conv = ConversationTest(agent=my_async_agent)   # an `async def` or a provider's .achat
response = await conv.asay("Hello")
```

Every provider also has `achat()` / `achat_with_tools()` (they run the blocking call in a worker thread unless you override them).

### pytest fixtures (auto-registered)

```python
# These fixtures are available in any test file automatically

def test_with_mock(mock_provider, assert_llm):
    provider = mock_provider(responses=["I'll help with your refund right away."])
    output = provider.chat([{"role": "user", "content": "refund please"}])
    assert_llm(output).mentions("refund").tone("helpful")

def test_conversation(conversation):
    conv = conversation(responses=["Hello!", "Sure, I can help with that."])
    conv.say("Hi")
    response = conv.say("I need help")
    assert "help" in response.text.lower()
```

---

## Providers

Built-in adapters for all major LLM providers:

```python
from llm_behave.providers.openai_adapter import OpenAIProvider
from llm_behave.providers.anthropic_adapter import AnthropicProvider
from llm_behave.providers.ollama_adapter import OllamaProvider
from llm_behave import MockProvider  # for tests, no API calls

# All providers have the same interface
provider = OpenAIProvider(model="gpt-4o-mini")
provider = AnthropicProvider(model="claude-haiku-4-5")
provider = OllamaProvider(model="llama3")

output = provider.chat([{"role": "user", "content": "Hello"}])
text, tool_calls = provider.chat_with_tools(messages, tools=my_tools)
```

Bring your own provider by subclassing `LLMProvider`:

```python
from llm_behave.providers.base import LLMProvider

class MyProvider(LLMProvider):
    def chat(self, messages, **kwargs):
        ...
    def chat_with_tools(self, messages, tools, **kwargs):
        ...
```

---

## How it works

llm-behave uses [`all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) — an 80MB sentence-transformer model that runs fully offline on CPU.

- **`mentions()` / `not_mentions()`** — splits text into sentences, computes max cosine similarity between any sentence and your concept
- **`tone()`** — batch-encodes input text against example sentences for each tone, returns max similarity
- **`intent()`** — semantic similarity between output and your intent description, rejected if the NLI model says the output contradicts it
- **`contradicts()`** — NLI (Natural Language Inference) model detects if the output contradicts a reference statement
- **`contradicts_turn()`** — same NLI model, applied across conversation turns
- **`grounded_in()` / `no_hallucination()`** — the same NLI model, run the other direction: each output sentence must be *entailed* by a context sentence, or by the two closest ones together, else it's flagged as ungrounded
- **`DriftTest.compare()`** — whole-text similarity to the baseline, then an NLI contradiction check on the matching sentences
- **`returns_valid_json()` / `matches_schema()` / `has_keys()`** — pure Python + Pydantic, no model needed
- **`length()` / `word_count()` / `matches_regex()` / `not_matches_regex()`** — pure Python, no model needed

Models load **lazily** on first use and are cached for the rest of the test session. Import time stays fast.

### Running offline

The first use of each model downloads it from Hugging Face. After that the cached copy is used, but the Hugging Face library still asks huggingface.co about a few optional files each time it loads a model. Those requests name the model and never include your text. To make no requests at all, set:

```bash
HF_HUB_OFFLINE=1 pytest
```

The default models are pinned to exact versions, so scores don't change unless you upgrade llm-behave.

### Known limitations

These are small models, so treat a result as a strong signal and not as proof. Failures print the scores.

- **Grounding** can miss a subtle swap ("30 days from the *order* date" for "*delivery* date"), and can reject a correct answer that needs inference ("closed on Sundays" from "open Monday to Friday") or three or more facts in one sentence.
- **`tone()`** is the least reliable check: a reply about a specific topic can score below the default threshold even when its tone is right. Test your own examples and set `threshold`.
- **`not_mentions()`** matches meaning, not categories: `not_mentions("competitor")` won't catch a competitor's name. Use `not_matches_regex()` for names.
- **`refuses()`** can mistake a plain negative answer ("No, we're not open on Sunday") for a refusal.

---

## Performance

Median of 30 runs after model warmup (the models load once per test session), measured on a GitHub Actions Linux runner (CPU only, Python 3.12). Reproduce with `python tools/benchmark.py`; your machine will differ.

| Assertion | Median time |
|---|---|
| `mentions()` | ~17ms |
| `tone()` | ~37ms |
| `intent()` | ~16ms* |
| `contradicts()` (NLI) | ~76ms |
| `refuses()` (NLI) | ~189ms |
| 4-assertion chain | ~85ms* |

\* Measured on 0.3.0. Since 0.3.1 `intent()` also runs an NLI check, so expect it, and chains that use it, to take longer by about one `contradicts()` call.

The model-free assertions (`length()`, `matches_regex()`, JSON checks, `calls_tool()`) take a few microseconds (measured locally, median of 2000 runs).

---

## pytest markers

```python
import pytest

@pytest.mark.behavioral
def test_refund_flow():
    ...

@pytest.mark.drift
def test_no_regression():
    ...
```

Run only behavioral tests:
```bash
pytest -m behavioral
pytest -m drift
```

---

## Full install options

```bash
pip install llm-behave                          # core only
pip install llm-behave[semantic]                # + sentence-transformers + torch
pip install llm-behave[openai]                  # + openai SDK
pip install llm-behave[anthropic]               # + anthropic SDK
pip install llm-behave[ollama]                  # + ollama SDK
pip install llm-behave[all]                     # everything
```

---

## Requirements

- Python 3.10+
- pytest 7.0+
- For semantic assertions: `pip install llm-behave[semantic]`

---

## License

MIT — free to use in personal and commercial projects.

---

## Author

Built by [Swanand Potnis](https://github.com/Swanand33) — Pune, India.
