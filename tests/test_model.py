"""Checks against the real DistilBERT SST-2 model.

Skipped unless RUN_MODEL_TESTS=1, because they download about 270 MB of weights.
"""

import os

import pytest

pytestmark = pytest.mark.skipif(os.environ.get("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1")


@pytest.fixture(scope="module")
def real():
    pytest.importorskip("torch")
    from bert_sentiment import SentimentAnalyzer

    return SentimentAnalyzer(device="cpu")


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("I really love this movie", "POSITIVE"),
        ("This film is terrible", "NEGATIVE"),
        ("Amazing acting and story", "POSITIVE"),
        pytest.param(
            "I will never watch this again",
            "NEGATIVE",
            marks=pytest.mark.xfail(strict=True, reason="known SST-2 model error: predicts POSITIVE (0.95)"),
        ),
    ],
)
def test_original_examples(real, text, label):
    p = real.predict_one(text)
    assert p.label == label
    assert p.score > 0.95


def test_long_input_is_truncated_not_crashing(real):
    assert real.predict_one("good " * 2000).label == "POSITIVE"


def test_explain_finds_the_sentiment_words(real):
    words = {w.word: w.weight for w in real.explain("The cast was brilliant but the plot was awful")}
    assert words["awful"] < -0.5
    assert min(words, key=words.get) in {"awful", "but"}
