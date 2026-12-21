# BERT Sentiment Analysis

**English** · [العربية](README.ar.md)

English sentiment classification with DistilBERT fine-tuned on SST-2, packaged as a tested Python library and command-line tool, with a browser demo that explains each prediction word by word and a reproducible evaluation on the SST-2 validation set.

**Live demo:** [aahmed339.github.io/bert-sentiment-analysis](https://aahmed339.github.io/bert-sentiment-analysis/) (runs fully in the browser; the first visit downloads a 67 MB model)

![Browser demo: the sentence "The cast was brilliant but the plot was awful" classified as negative, with "but" and "awful" highlighted as the words that drove the decision](screenshots/demo-en.png)

## Business problem

Teams that collect reviews, survey comments or support messages need a fast first read on tone before anyone opens the text. A pretrained transformer gives a strong baseline without labelled data or GPU training, but only if its accuracy, failure modes and confidence are measured rather than assumed.

## Objectives

- Wrap the pretrained model in clean, reusable code with input validation and batch processing.
- Show *why* the model decided, not just the label.
- Measure accuracy on a public benchmark with pinned model and dataset versions, so anyone can reproduce the numbers.
- Offer a zero-install demo that works on desktop and mobile, in English and Arabic.

## Main features

| Feature | Where |
| --- | --- |
| `SentimentAnalyzer` class: lazy model loading, batching, truncation of long text, both class probabilities | `bert_sentiment/analyzer.py` |
| Word-influence explanation (leave-one-word-out) | `SentimentAnalyzer.explain`, CLI `--explain`, web demo |
| CLI with text, JSON and CSV output, file or stdin input | `python -m bert_sentiment` |
| Reproducible SST-2 evaluation: metrics, confusion matrix, calibration, error list | `evaluate.py` → `reports/` |
| Browser demo with Arabic (RTL) and English (LTR) interface, batch scoring and evaluation view | `docs/` (GitHub Pages) |
| Original quick-start script, unchanged output format | `inference.py` |

## Screenshots

| Arabic interface | Mobile |
| --- | --- |
| ![Arabic RTL interface showing the known error on "I will never watch this again"](screenshots/demo-ar.png) | ![Mobile view in Arabic](screenshots/mobile-ar.png) |

![Batch scoring table](screenshots/batch-en.png)

![Evaluation view: accuracy, confusion matrix and the most confident mistakes](screenshots/evaluation-en.png)

## Model performance

Evaluated with `python evaluate.py` on the full SST-2 validation split (872 sentences) on CPU.

| Metric | Value |
| --- | --- |
| Accuracy | **91.06%** |
| Macro F1 | 0.910 |
| Negative: precision / recall | 0.925 / 0.890 |
| Positive: precision / recall | 0.898 / 0.930 |
| Misclassified | 78 of 872 |
| Expected calibration error (10 bins) | 0.078 |
| Mean confidence on wrong answers | 94.5% |

<p>
<img src="reports/confusion_matrix.png" width="380" alt="Confusion matrix: 381 true negatives, 47 false positives, 31 false negatives, 413 true positives">
<img src="reports/confidence.png" width="460" alt="Histogram of model confidence for correct and wrong predictions">
</p>

This matches the accuracy recorded in the checkpoint's model-card metadata (0.9106); the card's prose quotes 91.3% from the original release.

## Findings

- **Errors lean positive.** 47 negative sentences were called positive against 31 the other way, so negative recall (89.0%) trails positive recall (93.0%).
- **The model is overconfident when wrong.** Its mean confidence on mistakes is 94.5%, and most errors sit above 0.9 in the confidence chart. A high score is not proof of a correct label.
- **Contrast and irony are the main weakness.** The most confident errors mix praise and criticism ("clumsy … but … a terrific climax") or use irony ("the lower your expectations, the more you'll enjoy it"). The full list is in [`reports/errors.csv`](reports/errors.csv).
- **One of the original examples is misclassified.** "I will never watch this again" comes out POSITIVE (0.95). The explanation view shows "watch" pushing the score up, while "never" barely moves it. The test suite records this as a known failure rather than hiding it.
- **Explanations are most useful for mixed sentences.** In "The cast was brilliant but the plot was awful", removing "but" or "awful" flips the result; removing "brilliant" changes almost nothing because the model already gives the clause after "but" the weight.

## Dataset

[SST-2](https://huggingface.co/datasets/stanfordnlp/sst2) (Stanford Sentiment Treebank, binary): single sentences from movie reviews labelled positive or negative. Only the validation split is used here; the model was fine-tuned on the training split. Its test labels are not public.

## Reproducibility

`evaluate.py` pins the model and dataset to exact Hugging Face commits and records library versions and run time in `reports/metrics.json`. Inference is deterministic, so rerunning gives the same predictions on the same library versions.

| Item | Value |
| --- | --- |
| Model | `distilbert-base-uncased-finetuned-sst-2-english` @ `714eb0f` |
| Dataset | `stanfordnlp/sst2` validation @ `8d51e7e` |
| Run environment | Python 3.13, PyTorch 2.16, Transformers 5.27, CPU, 12 s |
| Browser model | `Xenova/distilbert-base-uncased-finetuned-sst-2-english` @ `0b6928e`, 8-bit ONNX |

The browser demo uses a quantised export of the same checkpoint, so its scores can differ slightly from Python (for example 0.9859 against 0.9478 on the sentence above). The labels for the sample sentences match.

## Technologies

Python · PyTorch · Hugging Face Transformers · DistilBERT · Transformers.js (ONNX Runtime Web) · Matplotlib · PyArrow · pytest · Ruff · GitHub Actions · GitHub Pages

## Installation and usage

```bash
git clone https://github.com/AAhmed339/bert-sentiment-analysis.git
cd bert-sentiment-analysis
pip install -r requirements.txt
```

Quick start (the original script):

```bash
python inference.py
```

```text
I really love this movie -> POSITIVE (0.9999)
This film is terrible -> NEGATIVE (0.9997)
Amazing acting and story -> POSITIVE (0.9999)
I will never watch this again -> POSITIVE (0.9478)
```

Command line:

```bash
python -m bert_sentiment "Not bad at all, actually quite charming"
python -m bert_sentiment --explain "The cast was brilliant but the plot was awful"
python -m bert_sentiment --file examples/reviews.txt --format csv > results.csv
```

Python:

```python
from bert_sentiment import SentimentAnalyzer

analyzer = SentimentAnalyzer()
result = analyzer.predict_one("Amazing acting and story")
print(result.label, round(result.positive, 4))

for word in analyzer.explain("The cast was brilliant but the plot was awful"):
    print(f"{word.word:>10} {word.weight:+.3f}")
```

Evaluation and tests:

```bash
pip install -r requirements-eval.txt pytest
python evaluate.py                  # rewrites reports/
pytest -q                           # fast tests with a stub model
RUN_MODEL_TESTS=1 pytest -q         # also runs the real model
```

Run the web demo locally:

```bash
mkdir -p _site/data && cp -r docs/. _site/ && cp reports/metrics.json reports/errors.csv _site/data/
python -m http.server -d _site 8000
```

## Project structure

```text
bert_sentiment/     library and CLI
docs/               browser demo (deployed to GitHub Pages)
reports/            evaluation output: metrics.json, errors.csv, figures
screenshots/        screenshots of the running demo
tests/              unit, CLI, metric and real-model tests
evaluate.py         reproducible SST-2 evaluation
inference.py        original quick-start script
```

## Limitations

- English only, and trained on movie-review sentences; accuracy on other domains (support tickets, social media) is untested.
- Two classes only: neutral or mixed text is forced into positive or negative.
- Inputs longer than 512 tokens are truncated.
- Leave-one-word-out explanations show sensitivity, not causal reasoning, and need one model pass per word.

## Author

**Ahmed Aljabri**
Data Analytics | Business Intelligence | Artificial Intelligence
[GitHub](https://github.com/AAhmed339) · [Portfolio](https://aahmed339.github.io)
