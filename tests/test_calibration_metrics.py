import pytest

from semfilter.calibration import fit_confidence_threshold, fit_tier1_thresholds, tier1_decide
from semfilter.metrics import (
    classification_report, estimated_cost, expected_calibration_error, reliability_table,
)


def test_tier1_thresholds_on_separable_scores():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]
    labels = [True] * 5 + [False] * 5
    fit = fit_tier1_thresholds(scores, labels, target_precision=1.0, min_support=2)
    assert fit["accept"] == pytest.approx(0.5)
    assert fit["reject"] == pytest.approx(0.4)
    assert fit["coverage"] == pytest.approx(1.0)


def test_tier1_thresholds_stop_before_mistakes():
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
    labels = [True, True, True, False, True, False]
    fit = fit_tier1_thresholds(scores, labels, target_precision=1.0, min_support=2)
    assert fit["accept"] == pytest.approx(0.7)
    assert fit["accept_count"] == 3


def test_tier1_thresholds_never_split_ties():
    # Three rows share score 0.8 and one of them is wrong; the threshold
    # cannot include only part of that group.
    scores = [0.9, 0.9, 0.8, 0.8, 0.8, 0.1]
    labels = [True, True, True, True, False, False]
    fit = fit_tier1_thresholds(scores, labels, target_precision=1.0, min_support=2)
    assert fit["accept"] == pytest.approx(0.9)
    assert fit["accept_count"] == 2


def test_tier1_switches_off_when_target_unreachable():
    fit = fit_tier1_thresholds([0.5, 0.4, 0.3, 0.2], [True, False, True, False], 0.95, min_support=2)
    assert fit["accept"] is None
    assert fit["reject"] is None
    assert fit["coverage"] == 0


def test_tier1_decide():
    assert tier1_decide(0.9, accept=0.8, reject=0.2) is True
    assert tier1_decide(0.1, accept=0.8, reject=0.2) is False
    assert tier1_decide(0.5, accept=0.8, reject=0.2) is None
    assert tier1_decide(0.9, accept=None, reject=0.2) is None
    assert tier1_decide(None, accept=0.8, reject=0.2) is None


def test_confidence_threshold_keeps_confident_correct_rows():
    confidences = [0.99, 0.98, 0.97, 0.9, 0.8, 0.6]
    correct = [True, True, True, False, True, False]
    fit = fit_confidence_threshold(confidences, correct, target_accuracy=1.0, min_support=2)
    assert fit["threshold"] == pytest.approx(0.97)
    assert fit["kept_fraction"] == pytest.approx(0.5)


def test_confidence_threshold_none_when_unreachable():
    fit = fit_confidence_threshold([0.9, 0.8], [False, False], 0.9, min_support=1)
    assert fit["threshold"] is None
    assert fit["kept_fraction"] == 0


def test_classification_report():
    report = classification_report([True, True, False, False], [True, False, True, False])
    assert report["tp"] == 1 and report["fp"] == 1 and report["fn"] == 1 and report["tn"] == 1
    assert report["precision"] == pytest.approx(0.5)
    assert report["recall"] == pytest.approx(0.5)
    assert report["f1"] == pytest.approx(0.5)
    assert report["accuracy"] == pytest.approx(0.5)


def test_report_with_no_positive_predictions_does_not_crash():
    report = classification_report([False, False], [True, False])
    assert report["precision"] == 0.0
    assert report["f1"] == 0.0


def test_ece_zero_when_perfectly_calibrated():
    confidences = [1.0, 1.0, 0.5, 0.5]
    correct = [True, True, True, False]
    assert expected_calibration_error(confidences, correct) == pytest.approx(0.0)


def test_ece_for_overconfident_model():
    # Always 100% sure, right only half the time -> ECE 0.5.
    assert expected_calibration_error([1.0] * 4, [True, False, True, False]) == pytest.approx(0.5)


def test_reliability_table_counts_every_row():
    rows = reliability_table([0.5, 0.65, 0.75, 0.95, 1.0], [True] * 5, bins=5)
    assert sum(row["count"] for row in rows) == 5


def test_estimated_cost_uses_assumed_prices():
    assert estimated_cost("llama3:latest", 1_000_000, 0) == pytest.approx(0.20)
    assert estimated_cost("unknown-model", 1000, 1000) == 0.0
