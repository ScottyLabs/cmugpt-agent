"""Keyword search over short texts, ranked with BM25.

It complements semantic search, which can miss a name, an amount, or a room number
that appears only once in a page.
"""

import math
import re
from array import array
from collections import Counter
from collections.abc import Iterable

# Standard BM25 parameters for term frequency saturation (k1) and document length normalization (b).
_REPETITION = 1.2
_LENGTH_PENALTY = 0.75

# Stop words excluded from keyword search, including common references to CMU.
_COMMON_WORDS = frozenset(
    [
        "a",
        "about",
        "all",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "can",
        "carnegie",
        "cmu",
        "could",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "me",
        "mellon",
        "more",
        "my",
        "no",
        "not",
        "of",
        "on",
        "or",
        "our",
        "out",
        "should",
        "so",
        "than",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "up",
        "us",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    ]
)


def _words(text: str) -> list[str]:
    """Tokenize text, remove stop words, and truncate words to six characters.

    Truncation lets words with different endings match. Numbers are kept whole.
    """
    return [
        word if word.isdigit() else word[:6]
        for word in re.findall(r"[a-z0-9]+", text.lower())
        if word not in _COMMON_WORDS
    ]


class KeywordIndex:
    """A BM25 keyword index keyed by document position."""

    def __init__(self, texts: Iterable[str]) -> None:
        # Document positions and term frequencies for each token.
        self._positions: dict[str, array[int]] = {}
        self._counts: dict[str, array[int]] = {}
        lengths: list[int] = []
        for position, text in enumerate(texts):
            words = _words(text)
            lengths.append(len(words))
            for word, count in Counter(words).items():
                self._positions.setdefault(word, array("I")).append(position)
                self._counts.setdefault(word, array("I")).append(count)
        mean = sum(lengths) / len(lengths) if lengths else 0
        self._penalties = [
            _REPETITION * (1 - _LENGTH_PENALTY + _LENGTH_PENALTY * length / (mean or 1))
            for length in lengths
        ]

    def scores(self, query: str) -> dict[int, float]:
        """Return the BM25 score of every document that shares a token with a query."""
        scores: dict[int, float] = {}
        for word in set(_words(query)):
            positions = self._positions.get(word)
            if positions is None:
                continue
            total, found = len(self._penalties), len(positions)
            weight = math.log(1 + (total - found + 0.5) / (found + 0.5))
            for position, count in zip(positions, self._counts[word], strict=True):
                gain = count * (_REPETITION + 1) / (count + self._penalties[position])
                scores[position] = scores.get(position, 0.0) + weight * gain
        return scores
