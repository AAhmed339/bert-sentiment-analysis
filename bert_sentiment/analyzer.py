"""Sentiment analysis with a DistilBERT model fine-tuned on SST-2."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass

DEFAULT_MODEL = "distilbert-base-uncased-finetuned-sst-2-english"
LABELS = ("NEGATIVE", "POSITIVE")

_WORD_RE = re.compile(r"\S+")


@dataclass(frozen=True)
class Prediction:
    """Result for one input text."""

    text: str
    label: str
    score: float
    positive: float
    negative: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class WordInfluence:
    """How much one word pushes the prediction toward POSITIVE (>0) or NEGATIVE (<0)."""

    word: str
    weight: float


def _default_factory(model_name: str, device: int | str | None):
    from transformers import pipeline

    return pipeline("sentiment-analysis", model=model_name, device=device)


class SentimentAnalyzer:
    """Thin, testable wrapper around the Hugging Face ``sentiment-analysis`` pipeline.

    The model is loaded lazily on first use, so creating the object is cheap.
    ``pipeline_factory`` lets tests inject a fake pipeline without downloading weights.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        device: int | str | None = None,
        batch_size: int = 16,
        pipeline_factory: Callable[[str, int | str | None], Callable] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._factory = pipeline_factory or _default_factory
        self._pipe: Callable | None = None

    @property
    def pipe(self) -> Callable:
        if self._pipe is None:
            self._pipe = self._factory(self.model_name, self.device)
        return self._pipe

    @staticmethod
    def _clean(texts: Iterable[str]) -> list[str]:
        cleaned = []
        for i, text in enumerate(texts):
            if not isinstance(text, str):
                raise TypeError(f"input #{i} is {type(text).__name__}, expected str")
            text = " ".join(text.split())
            if not text:
                raise ValueError(f"input #{i} is empty")
            cleaned.append(text)
        return cleaned

    def _scores(self, texts: list[str]) -> list[dict[str, float]]:
        raw = self.pipe(texts, top_k=None, truncation=True, batch_size=self.batch_size)
        # A single string may come back as a flat list of label dicts.
        if raw and isinstance(raw[0], dict):
            raw = [raw]
        out = []
        for row in raw:
            probs = {item["label"].upper(): float(item["score"]) for item in row}
            missing = set(LABELS) - probs.keys()
            if missing:
                raise RuntimeError(f"model did not return labels {sorted(missing)}")
            out.append(probs)
        return out

    def predict(self, texts: str | Sequence[str]) -> list[Prediction]:
        """Classify one text or a list of texts."""
        if isinstance(texts, str):
            texts = [texts]
        cleaned = self._clean(texts)
        if not cleaned:
            return []
        results = []
        for text, probs in zip(cleaned, self._scores(cleaned), strict=True):
            pos, neg = probs["POSITIVE"], probs["NEGATIVE"]
            label = "POSITIVE" if pos >= neg else "NEGATIVE"
            results.append(Prediction(text, label, max(pos, neg), pos, neg))
        return results

    def predict_one(self, text: str) -> Prediction:
        return self.predict([text])[0]

    def explain(self, text: str) -> list[WordInfluence]:
        """Leave-one-word-out attribution.

        Each word is removed in turn; the drop in POSITIVE probability is that
        word's weight. It is model-agnostic and needs ``n_words + 1`` forward passes.
        """
        (text,) = self._clean([text])
        words = _WORD_RE.findall(text)
        if len(words) == 1:
            base = self._scores([text])[0]["POSITIVE"]
            return [WordInfluence(words[0], base - 0.5)]
        variants = [text] + [" ".join(words[:i] + words[i + 1 :]) for i in range(len(words))]
        scores = [s["POSITIVE"] for s in self._scores(variants)]
        base = scores[0]
        return [WordInfluence(w, base - s) for w, s in zip(words, scores[1:], strict=True)]
