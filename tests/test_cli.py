import csv
import io
import json

from bert_sentiment.cli import main


def test_text_output_matches_original_script_format(analyzer, capsys):
    assert main(["I really love this movie"], analyzer=analyzer) == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("I really love this movie -> POSITIVE (")
    assert out.endswith(")")


def test_json_with_explanations(analyzer, capsys):
    assert main(["--format", "json", "--explain", "good but boring"], analyzer=analyzer) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["label"] in {"POSITIVE", "NEGATIVE"}
    assert [w["word"] for w in row["words"]] == ["good", "but", "boring"]


def test_csv_from_file(analyzer, capsys, tmp_path):
    f = tmp_path / "in.txt"
    f.write_text("amazing story\n\nbad acting\n", encoding="utf-8")
    assert main(["--file", str(f), "--format", "csv"], analyzer=analyzer) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert [r["label"] for r in rows] == ["POSITIVE", "NEGATIVE"]


def test_no_input_is_usage_error(analyzer, capsys):
    assert main([], analyzer=analyzer) == 2
    assert "error" in capsys.readouterr().err


def test_blank_argument_is_reported(analyzer, capsys):
    assert main(["  "], analyzer=analyzer) == 2
    assert "empty" in capsys.readouterr().err
