"""BERT sentiment analysis: library, CLI and browser demo."""

from .analyzer import DEFAULT_MODEL, Prediction, SentimentAnalyzer, WordInfluence

__all__ = ["DEFAULT_MODEL", "Prediction", "SentimentAnalyzer", "WordInfluence"]
__version__ = "1.0.0"
