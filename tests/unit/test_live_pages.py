"""Unit tests for keyword search."""

from cmugpt.knowledge.keywords import KeywordIndex


def test_keyword_scores() -> None:
    texts = ["Printers in Porter Hall", "The printer", "Dining hours", ""]
    scores = KeywordIndex(texts).scores("Where is the PRINTER in Porter Hall at CMU?")
    # A text with more of the words scores higher, and other endings match.
    assert set(scores) == {0, 1} and scores[0] > scores[1]
    assert KeywordIndex(texts).scores("what is the") == {}
    assert KeywordIndex([]).scores("printer") == {}
