"""Evaluate the classifier on the SST-2 validation split (872 labelled sentences).

The model and dataset are pinned to exact Hugging Face revisions so the numbers in
``reports/`` can be reproduced. Inference is deterministic; no sampling is involved.

    pip install -r requirements.txt -r requirements-eval.txt
    python evaluate.py              # writes reports/metrics.json, errors.csv and figures
    python evaluate.py --limit 100  # quick smoke run
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

from bert_sentiment import DEFAULT_MODEL, SentimentAnalyzer

MODEL_REVISION = "714eb0fa89d2f80546fda750413ed43d93601a13"
DATASET = "stanfordnlp/sst2"
DATASET_REVISION = "8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb"
LABELS = ("NEGATIVE", "POSITIVE")  # SST-2: 0 = negative, 1 = positive


def load_validation(limit: int | None = None) -> tuple[list[str], list[int]]:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(
        DATASET,
        "data/validation-00000-of-00001.parquet",
        repo_type="dataset",
        revision=DATASET_REVISION,
    )
    table = pq.read_table(path, columns=["sentence", "label"]).to_pydict()
    texts, labels = table["sentence"], table["label"]
    if limit:
        texts, labels = texts[:limit], labels[:limit]
    return [t.strip() for t in texts], [int(y) for y in labels]


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict:
    """Accuracy, per-class precision/recall/F1, macro F1 and the 2x2 confusion matrix."""
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and the same length")
    cm = [[0, 0], [0, 0]]
    for t, p in zip(y_true, y_pred, strict=True):
        cm[t][p] += 1
    per_class = {}
    for k, name in enumerate(LABELS):
        tp = cm[k][k]
        fp = cm[1 - k][k]
        fn = cm[k][1 - k]
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1, "support": tp + fn}
    return {
        "n": len(y_true),
        "accuracy": (cm[0][0] + cm[1][1]) / len(y_true),
        "macro_f1": sum(c["f1"] for c in per_class.values()) / 2,
        "per_class": per_class,
        "confusion_matrix": {"labels": list(LABELS), "rows_true_cols_pred": cm},
    }


def expected_calibration_error(conf: list[float], correct: list[bool], bins: int = 10) -> float:
    total, ece = len(conf), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if lo < c <= hi or (b == 0 and c == lo)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            avg = sum(conf[i] for i in idx) / len(idx)
            ece += len(idx) / total * abs(acc - avg)
    return ece


def plot(metrics: dict, conf: list[float], correct: list[bool], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, paper, neg, pos = "#1d1b16", "#f6f1e7", "#b2402e", "#1f6f5c"
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "axes.labelcolor": ink})

    cm = metrics["confusion_matrix"]["rows_true_cols_pred"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=160, facecolor=paper)
    ax.set_facecolor(paper)
    ax.imshow(cm, cmap="Greys", vmin=0, vmax=max(map(max, cm)) * 1.6)
    for i in range(2):
        for j in range(2):
            color = pos if i == j else neg
            share = cm[i][j] / sum(cm[i])
            ax.text(
                j, i, f"{cm[i][j]}\n{share:.1%} of row", ha="center", va="center", color=color, fontsize=13
            )
    ax.set_xticks([0, 1], LABELS)
    ax.set_yticks([0, 1], LABELS)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"SST-2 validation, n = {metrics['n']}", loc="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", facecolor=paper)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=160, facecolor=paper)
    ax.set_facecolor(paper)
    edges = [0.5 + i * 0.025 for i in range(21)]
    right = [c for c, ok in zip(conf, correct, strict=True) if ok]
    wrong = [c for c, ok in zip(conf, correct, strict=True) if not ok]
    ax.hist([right, wrong], bins=edges, stacked=True, color=[pos, neg], label=["correct", "wrong"])
    ax.set_yscale("log")
    ax.set_xlabel("Model confidence (probability of predicted label)")
    ax.set_ylabel("Sentences (log scale)")
    ax.legend(frameon=False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "confidence.png", facecolor=paper)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--limit", type=int, help="evaluate only the first N sentences")
    ap.add_argument("--out", default="reports")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args(argv)

    import torch
    import transformers
    from transformers import pipeline

    torch.manual_seed(0)
    texts, y_true = load_validation(args.limit)
    analyzer = SentimentAnalyzer(
        batch_size=args.batch_size,
        pipeline_factory=lambda name, device: pipeline(
            "sentiment-analysis", model=name, revision=MODEL_REVISION, device="cpu"
        ),
    )
    start = time.perf_counter()
    preds = analyzer.predict(texts)
    seconds = time.perf_counter() - start

    y_pred = [LABELS.index(p.label) for p in preds]
    correct = [t == p for t, p in zip(y_true, y_pred, strict=True)]
    conf = [p.score for p in preds]
    metrics = compute_metrics(y_true, y_pred)
    metrics["ece_10_bins"] = expected_calibration_error(conf, correct)
    metrics["mean_confidence_wrong"] = sum(c for c, ok in zip(conf, correct, strict=True) if not ok) / max(
        1, correct.count(False)
    )
    metrics["reproducibility"] = {
        "model": DEFAULT_MODEL,
        "model_revision": MODEL_REVISION,
        "dataset": DATASET,
        "dataset_split": "validation",
        "dataset_revision": DATASET_REVISION,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "seconds": round(seconds, 1),
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    errors = sorted(
        (p for p, ok in zip(preds, correct, strict=True) if not ok), key=lambda p: p.score, reverse=True
    )
    with (out / "errors.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["text", "true_label", "predicted", "confidence"])
        for p in errors:
            true = "NEGATIVE" if p.label == "POSITIVE" else "POSITIVE"
            w.writerow([p.text, true, p.label, f"{p.score:.4f}"])
    if not args.no_plots:
        plot(metrics, conf, correct, out)

    print(f"accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro_f1']:.4f} | n {metrics['n']}")
    print(f"errors: {len(errors)} | ECE {metrics['ece_10_bins']:.4f} | {seconds:.1f}s on CPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
