import math

import pytest

from bert_sentiment import SentimentAnalyzer

POS = {"love", "amazing", "great", "good"}
NEG = {"terrible", "never", "bad", "boring"}


class FakePipeline:
    """Keyword model with the same call signature and output shape as the HF pipeline."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts, top_k=None, truncation=True, batch_size=16):
        self.calls.append(list(texts))
        out = []
        for text in texts:
            words = text.lower().split()
            z = sum(w in POS for w in words) - sum(w in NEG for w in words)
            pos = 1 / (1 + math.exp(-2 * z))
            out.append([{"label": "POSITIVE", "score": pos}, {"label": "NEGATIVE", "score": 1 - pos}])
        return out


@pytest.fixture
def fake_pipe():
    return FakePipeline()


@pytest.fixture
def analyzer(fake_pipe):
    return SentimentAnalyzer(pipeline_factory=lambda name, device: fake_pipe)
