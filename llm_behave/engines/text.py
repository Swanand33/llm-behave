"""Text utilities shared by the engines and assertions. Pure Python, no ML."""

from __future__ import annotations

import re

# A sentence ends at ., ! or ? only when followed by whitespace -- so "$4.99",
# "v2.1" and "example.com" stay intact. Blank lines and list items also start
# a new sentence, since LLMs often emit bullet points without trailing periods.
_SENTENCE_BOUNDARY = re.compile(
    r"(?<=[.!?])\s+"
    r"|\n\s*\n"
    r"|\n(?=\s*(?:[-*•]|\d+[.)])\s)"
)

# Abbreviations whose trailing period must not end a sentence ("e.g. section 2").
_ABBREVIATIONS = frozenset({
    "e.g.", "i.e.", "etc.", "vs.", "approx.", "dr.", "mr.", "mrs.", "ms.",
    "prof.", "st.", "no.", "inc.", "ltd.", "co.", "corp.", "jr.", "sr.",
})

_TRAILING_PUNCTUATION = ".!?"

# A chunk that is only a list number ("1." / "2)") belongs to the next chunk.
_LIST_NUMBER = re.compile(r"\d+[.)]")


# Conversational filler that states nothing about the source material. Each pattern must
# match the whole sentence, so a claim attached to a pleasantry is still checked.
_ANYTHING = r"(?:any|other|more|further|additional|questions?|help|assistance|else|anything| )+"
_FILLER = re.compile(
    r"(?:(?:hi|hello|hey|sure|sure thing|of course|certainly|absolutely|okay|ok)(?: there)?"
    r"|(?:great|good) question"
    r"|(?:thanks|thank you)(?: so much| very much)?"
    r"(?: for (?:asking|reaching out|contacting us|your question|your message))?"
    r"|(?:i(?:'m| am|'d be| would be) )?(?:happy|glad) to help(?: you)?(?: with (?:that|this))?"
    r"|i hope (?:this|that) helps"
    r"|(?:please )?(?:feel free to |don't hesitate to )?(?:let me know|reach out|ask)"
    r"(?: if (?:you have|you need|there is|there's) " + _ANYTHING + r")?"
    r"|(?:is there )?anything else i can help(?: you)?(?: with)?"
    r"|have a (?:great|nice|good|wonderful) day)",
    re.IGNORECASE,
)


def is_filler(sentence: str) -> bool:
    """True if the sentence is only a pleasantry, e.g. "Happy to help!"."""
    normalized = sentence.replace("\u2019", "'").strip().rstrip(_TRAILING_PUNCTUATION + ", ")
    return _FILLER.fullmatch(normalized) is not None


def _is_continuation(chunk: str) -> bool:
    """True if a split after `chunk` was a false sentence boundary.

    Only the last word matters, so this never needs the text merged before `chunk`.
    """
    last_word = chunk.split()[-1]
    return last_word.lower() in _ABBREVIATIONS or bool(_LIST_NUMBER.fullmatch(chunk))


def split_sentences(text: str) -> list[str]:
    """Split text into non-empty, trimmed sentences.

    Trailing sentence punctuation is stripped from each sentence. Returns
    [text] for non-empty text with no boundaries, and [] for blank text.
    """
    chunks = [c.strip() for c in _SENTENCE_BOUNDARY.split(text) if c and c.strip()]

    merged: list[list[str]] = []
    for chunk in chunks:
        if merged and _is_continuation(merged[-1][-1]):
            merged[-1].append(chunk)
        else:
            merged.append([chunk])

    sentences = [" ".join(parts).rstrip(_TRAILING_PUNCTUATION).strip() for parts in merged]
    sentences = [s for s in sentences if s]
    if not sentences and text.strip():
        return [text.strip()]
    return sentences
