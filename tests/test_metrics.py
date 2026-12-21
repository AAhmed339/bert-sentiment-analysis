import pytest

from evaluate import compute_metrics, expected_calibration_error


def test_perfect_predictions():
    m = compute_metrics([0, 1, 1, 0], [0, 1, 1, 0])
    assert m["accuracy"] == 1 and m["macro_f1"] == 1
    assert m["confusion_matrix"]["rows_true_cols_pred"] == [[2, 0], [0, 2]]


def test_hand_computed_case():
    # true:  N N N P P P P P ; pred: N N P P P P N P
    m = compute_metrics([0, 0, 0, 1, 1, 1, 1, 1], [0, 0, 1, 1, 1, 1, 0, 1])
    assert m["confusion_matrix"]["rows_true_cols_pred"] == [[2, 1], [1, 4]]
    assert m["accuracy"] == pytest.approx(6 / 8)
    assert m["per_class"]["POSITIVE"]["precision"] == pytest.approx(4 / 5)
    assert m["per_class"]["NEGATIVE"]["recall"] == pytest.approx(2 / 3)
    assert m["per_class"]["POSITIVE"]["support"] == 5


def test_metrics_input_validation():
    with pytest.raises(ValueError):
        compute_metrics([], [])
    with pytest.raises(ValueError):
        compute_metrics([0], [0, 1])


def test_ece_zero_when_confidence_matches_accuracy():
    assert expected_calibration_error([1.0, 1.0], [True, True]) == 0
    assert expected_calibration_error([0.95] * 4, [True] * 4) == pytest.approx(0.05)
