"""Compare two texts for conflicting meaning, using the embedding and NLI models together.

Neither model is enough alone. Embeddings put "you can get a refund" and "you cannot get
a refund" close together (about 0.97), and the NLI model sometimes calls two unrelated
statements a contradiction. So a conflict needs both: the same topic and an NLI
contradiction.
"""

from __future__ import annotations

import numpy as np

from llm_behave.engines.text import split_sentences

# Unrelated statements score about 0.15-0.35, real contradictions about 0.65 and up.
SAME_TOPIC = 0.30
# Stricter: used to pair up the sentences of two versions of the same reply.
_ALIGNED = 0.50


def _similarity_matrix(rows: list[str], cols: list[str]) -> np.ndarray:
    """Cosine similarity of every row text with every column text, shape (rows, cols)."""
    from llm_behave.engines.semantic import get_semantic_engine

    embeddings = get_semantic_engine().encode_batch(rows + cols)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    unit = np.divide(embeddings, norms, out=np.zeros_like(embeddings), where=norms != 0)
    matrix: np.ndarray = unit[: len(rows)] @ unit[len(rows) :].T
    return matrix


def same_topic(text_a: str, text_b: str, threshold: float = SAME_TOPIC) -> bool:
    """True if any sentence of one text is about the same thing as one of the other."""
    a, b = split_sentences(text_a), split_sentences(text_b)
    if not a or not b:
        return False
    return bool(_similarity_matrix(a, b).max() >= threshold)


def closest_sentences(query: str, sentences: list[str], k: int = 2) -> list[str]:
    """The k sentences most similar to query, in their original order."""
    if len(sentences) <= k:
        return list(sentences)
    scores = _similarity_matrix([query], sentences)[0]
    return [sentences[i] for i in sorted(np.argsort(scores)[-k:])]


def strongest_conflict(reference: str, text: str) -> tuple[float, str, str]:
    """Find the sentence of `text` that most contradicts its counterpart in `reference`.

    Each sentence is compared with the most similar reference sentence, in both
    directions, because NLI contradiction scores are not symmetric. Returns
    (contradiction probability, reference sentence, text sentence), or (0.0, "", "")
    when no sentences line up.
    """
    from llm_behave.engines.contradiction import get_contradiction_engine

    old, new = split_sentences(reference), split_sentences(text)
    if not old or not new:
        return 0.0, "", ""

    matrix = _similarity_matrix(new, old)
    pairs = []
    for row, sentence in enumerate(new):
        col = int(np.argmax(matrix[row]))
        if matrix[row, col] >= _ALIGNED and old[col] != sentence:
            pairs.append((old[col], sentence))
    if not pairs:
        return 0.0, "", ""

    engine = get_contradiction_engine()
    scores = engine.contradiction_scores(pairs + [(b, a) for a, b in pairs])
    best = np.maximum(scores[: len(pairs)], scores[len(pairs) :])
    index = int(np.argmax(best))
    return float(best[index]), pairs[index][0], pairs[index][1]
