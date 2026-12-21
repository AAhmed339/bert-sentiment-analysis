import pytest

from bert_sentiment import DEFAULT_MODEL, SentimentAnalyzer


def test_model_is_loaded_lazily_once():
    loads = []

    def factory(name, device):
        loads.append(name)
        return lambda texts, **kw: (
            [[{"label": "POSITIVE", "score": 0.9}, {"label": "NEGATIVE", "score": 0.1}]] * len(texts)
        )

    a = SentimentAnalyzer(pipeline_factory=factory)
    assert loads == []
    a.predict("fine")
    a.predict(["ok", "sure"])
    assert loads == [DEFAULT_MODEL]


def test_predict_labels_and_probabilities(analyzer):
    pos, neg = analyzer.predict(["I really love this movie", "This film is terrible"])
    assert pos.label == "POSITIVE" and neg.label == "NEGATIVE"
    assert pos.positive + pos.negative == pytest.approx(1)
    assert pos.score == pytest.approx(max(pos.positive, pos.negative))


def test_single_string_and_whitespace_normalisation(analyzer):
    (p,) = analyzer.predict("  amazing \n  acting ")
    assert p.text == "amazing acting"


def test_flat_output_for_single_input_is_supported():
    flat = [{"label": "NEGATIVE", "score": 0.8}, {"label": "POSITIVE", "score": 0.2}]
    a = SentimentAnalyzer(pipeline_factory=lambda n, d: lambda texts, **kw: flat)
    assert a.predict_one("meh").label == "NEGATIVE"


@pytest.mark.parametrize("bad", ["", "   ", ["ok", ""]])
def test_empty_input_rejected(analyzer, bad):
    with pytest.raises(ValueError):
        analyzer.predict(bad)


def test_non_string_rejected(analyzer):
    with pytest.raises(TypeError):
        analyzer.predict(["ok", 3])


def test_empty_list_returns_empty(analyzer, fake_pipe):
    assert analyzer.predict([]) == []
    assert fake_pipe.calls == []


def test_missing_label_is_an_error():
    a = SentimentAnalyzer(
        pipeline_factory=lambda n, d: lambda t, **k: [[{"label": "POSITIVE", "score": 1.0}]]
    )
    with pytest.raises(RuntimeError):
        a.predict("x")


def test_batch_size_validation():
    with pytest.raises(ValueError):
        SentimentAnalyzer(batch_size=0)


def test_explain_signs_and_single_batch(analyzer, fake_pipe):
    words = analyzer.explain("great cast but terrible ending")
    weights = {w.word: w.weight for w in words}
    assert [w.word for w in words] == ["great", "cast", "but", "terrible", "ending"]
    assert weights["great"] > 0 > weights["terrible"]
    assert weights["cast"] == pytest.approx(0)
    assert len(fake_pipe.calls) == 1 and len(fake_pipe.calls[0]) == 6


def test_explain_single_word(analyzer):
    (w,) = analyzer.explain("amazing")
    assert w.word == "amazing" and w.weight > 0
