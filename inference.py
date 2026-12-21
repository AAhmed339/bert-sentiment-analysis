"""Quick demo: classify a few sample sentences.

Run with ``python inference.py``. For your own text use ``python -m bert_sentiment``.
"""

from bert_sentiment import SentimentAnalyzer

TESTS = [
    "I really love this movie",
    "This film is terrible",
    "Amazing acting and story",
    "I will never watch this again",
]


def main() -> None:
    analyzer = SentimentAnalyzer()
    for result in analyzer.predict(TESTS):
        print(f"{result.text} -> {result.label} ({result.score:.4f})")


if __name__ == "__main__":
    main()
