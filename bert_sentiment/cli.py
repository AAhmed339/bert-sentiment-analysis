"""Command-line interface.

Examples::

    python -m bert_sentiment "I really love this movie"
    python -m bert_sentiment --file examples/reviews.txt --format csv > results.csv
    python -m bert_sentiment --explain "Great cast, but the ending was terrible"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .analyzer import DEFAULT_MODEL, SentimentAnalyzer


def _read_lines(path: str) -> list[str]:
    stream = sys.stdin if path == "-" else Path(path).open(encoding="utf-8")
    with stream:
        return [line.strip() for line in stream if line.strip()]


def _bar(weight: float, width: int = 20) -> str:
    n = min(width, round(abs(weight) * width * 2))
    return ("+" if weight >= 0 else "-") * n


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bert-sentiment",
        description="Classify English text as POSITIVE or NEGATIVE with DistilBERT (SST-2).",
    )
    p.add_argument("texts", nargs="*", help="one or more sentences")
    p.add_argument("-f", "--file", help="text file with one sentence per line ('-' for stdin)")
    p.add_argument("--format", choices=["text", "json", "csv"], default="text")
    p.add_argument("--explain", action="store_true", help="show per-word influence")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model id")
    p.add_argument("--batch-size", type=int, default=16)
    return p


def main(argv: list[str] | None = None, analyzer: SentimentAnalyzer | None = None) -> int:
    args = build_parser().parse_args(argv)
    texts = list(args.texts)
    if args.file:
        texts += _read_lines(args.file)
    if not texts:
        build_parser().print_usage(sys.stderr)
        print("error: give at least one sentence or --file", file=sys.stderr)
        return 2

    analyzer = analyzer or SentimentAnalyzer(args.model, batch_size=args.batch_size)
    try:
        preds = analyzer.predict(texts)
    except (ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        rows = [p.to_dict() for p in preds]
        if args.explain:
            for row in rows:
                row["words"] = [
                    {"word": w.word, "weight": round(w.weight, 4)} for w in analyzer.explain(row["text"])
                ]
        json.dump(rows, sys.stdout, ensure_ascii=False, indent=2)
        print()
    elif args.format == "csv":
        writer = csv.writer(sys.stdout)
        writer.writerow(["text", "label", "score", "positive", "negative"])
        for p in preds:
            writer.writerow([p.text, p.label, f"{p.score:.4f}", f"{p.positive:.4f}", f"{p.negative:.4f}"])
    else:
        for p in preds:
            print(f"{p.text} -> {p.label} ({p.score:.4f})")
            if args.explain:
                for w in analyzer.explain(p.text):
                    print(f"    {w.word:<18} {w.weight:+.3f} {_bar(w.weight)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
