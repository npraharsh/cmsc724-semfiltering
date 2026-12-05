"""Evaluation metrics: classification quality, calibration error, cost."""

from .settings import PRICE_PER_MILLION_TOKENS


def confusion(predictions, labels):
    """Count true/false positives/negatives."""
    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    for predicted, actual in zip(predictions, labels):
        if predicted and actual:
            counts["tp"] += 1
        elif predicted and not actual:
            counts["fp"] += 1
        elif not predicted and not actual:
            counts["tn"] += 1
        else:
            counts["fn"] += 1
    return counts


def _safe_divide(top, bottom):
    if bottom == 0:
        return 0.0
    return top / bottom


def classification_report(predictions, labels):
    """Precision, recall, F1 (for the TRUE class) and accuracy."""
    counts = confusion(predictions, labels)
    tp = counts["tp"]
    fp = counts["fp"]
    tn = counts["tn"]
    fn = counts["fn"]

    precision = _safe_divide(tp, tp + fp)
    recall = _safe_divide(tp, tp + fn)
    f1 = _safe_divide(2 * precision * recall, precision + recall)
    accuracy = _safe_divide(tp + tn, tp + tn + fp + fn)

    report = dict(counts)
    report["precision"] = precision
    report["recall"] = recall
    report["f1"] = f1
    report["accuracy"] = accuracy
    report["n"] = tp + tn + fp + fn
    return report


def reliability_table(confidences, correct, bins=5):
    """Group predictions by confidence and compare with actual accuracy.

    Confidence of a binary prediction is between 0.5 and 1, so the bins
    split [0.5, 1.0] into equal widths.
    """
    width = 0.5 / bins
    rows = []
    for index in range(bins):
        low = 0.5 + index * width
        high = low + width
        members = []
        for value, ok in zip(confidences, correct):
            in_bin = low <= value < high
            if index == bins - 1 and value == 1.0:
                in_bin = True
            if in_bin:
                members.append((value, ok))

        if members:
            mean_confidence = sum(value for value, _ in members) / len(members)
            accuracy = sum(1 for _, ok in members if ok) / len(members)
        else:
            mean_confidence = None
            accuracy = None

        rows.append({
            "bin_low": round(low, 3),
            "bin_high": round(high, 3),
            "count": len(members),
            "mean_confidence": mean_confidence,
            "accuracy": accuracy,
        })
    return rows


def expected_calibration_error(confidences, correct, bins=5):
    """ECE: average |confidence - accuracy| over bins, weighted by size."""
    total = len(confidences)
    if total == 0:
        return 0.0
    error = 0.0
    for row in reliability_table(confidences, correct, bins):
        if row["count"] == 0:
            continue
        gap = abs(row["mean_confidence"] - row["accuracy"])
        error += gap * row["count"] / total
    return error


def estimated_cost(model, prompt_tokens, output_tokens):
    """Dollar cost under the ASSUMED prices in settings.py."""
    prices = PRICE_PER_MILLION_TOKENS.get(model)
    if prices is None:
        return 0.0
    return (prompt_tokens * prices["input"] + output_tokens * prices["output"]) / 1_000_000
