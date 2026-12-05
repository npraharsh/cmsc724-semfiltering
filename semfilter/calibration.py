"""Choose thresholds on the dev split.

Tier 1 (embeddings): two thresholds on a similarity score.
    score >= accept  -> answer TRUE  without calling an LLM
    score <= reject  -> answer FALSE without calling an LLM
    otherwise        -> pass to the next tier
We pick each threshold so that the rows it decides on dev have at least the
target precision, while deciding as many rows as possible.

Tier 2 (small LLM): one threshold on confidence.
    confidence >= threshold -> keep the small model's answer
    otherwise               -> escalate to the large model
We pick the lowest threshold whose kept rows have at least the target
accuracy on dev.

All of these are fitted on ~100 dev rows per dataset, so they are noisy. The
experiments report how well the targets hold on the separate test split.
"""


def _best_prefix(items, target, min_support):
    """items: list of (value, is_correct) sorted from most to least confident.

    Returns the index k (exclusive) of the longest prefix items[:k] whose
    accuracy is >= target and that has at least min_support rows. Returns 0
    if no prefix qualifies.
    """
    best_k = 0
    correct = 0
    for index, (value, is_correct) in enumerate(items):
        if is_correct:
            correct += 1
        size = index + 1

        # A threshold is a value, so rows with equal values are always
        # decided together. Only cut where the next value is different.
        is_last = index == len(items) - 1
        if not is_last and items[index + 1][0] == value:
            continue

        if size >= min_support and correct / size >= target:
            best_k = size
    return best_k


def fit_tier1_thresholds(scores, labels, target_precision=0.95, min_support=5):
    """Fit accept and reject thresholds on a Tier 1 score.

    scores: list of floats (higher = more likely TRUE)
    labels: list of bools (ground truth)

    Returns a dict with keys accept, reject (either may be None, meaning
    that side is switched off), and the dev coverage/precision of each side.
    """
    pairs = list(zip(scores, labels))

    # Accept side: walk from the highest score down.
    by_score_desc = sorted(pairs, key=lambda pair: pair[0], reverse=True)
    accept_items = [(score, label is True) for score, label in by_score_desc]
    accept_k = _best_prefix(accept_items, target_precision, min_support)

    # Reject side: walk from the lowest score up.
    by_score_asc = sorted(pairs, key=lambda pair: pair[0])
    reject_items = [(score, label is False) for score, label in by_score_asc]
    reject_k = _best_prefix(reject_items, target_precision, min_support)

    accept = None
    if accept_k > 0:
        accept = by_score_desc[accept_k - 1][0]

    reject = None
    if reject_k > 0:
        reject = by_score_asc[reject_k - 1][0]

    # The two regions must not overlap. If they do (only possible with a
    # very low target), switch off the side that decides fewer rows.
    if accept is not None and reject is not None and reject >= accept:
        if accept_k >= reject_k:
            reject = None
            reject_k = 0
        else:
            accept = None
            accept_k = 0

    total = max(len(pairs), 1)
    return {
        "accept": accept,
        "reject": reject,
        "accept_count": accept_k,
        "reject_count": reject_k,
        "coverage": (accept_k + reject_k) / total,
        "accept_precision": _precision(by_score_desc[:accept_k], True),
        "reject_precision": _precision(by_score_asc[:reject_k], False),
    }


def _precision(pairs, wanted_label):
    if not pairs:
        return None
    hits = sum(1 for _, label in pairs if label is wanted_label)
    return hits / len(pairs)


def tier1_decide(score, accept, reject):
    """Apply Tier 1 thresholds. Returns True, False or None (= undecided)."""
    if score is None:
        return None
    if accept is not None and score >= accept:
        return True
    if reject is not None and score <= reject:
        return False
    return None


def fit_confidence_threshold(confidences, correct, target_accuracy=0.95, min_support=5):
    """Fit the Tier 2 escalation threshold.

    confidences: list of floats in [0.5, 1]
    correct:     list of bools (was the small model right?)

    Returns a dict with the threshold (None means "always escalate") and the
    dev fraction kept by Tier 2 and its accuracy.
    """
    pairs = sorted(zip(confidences, correct), key=lambda pair: pair[0], reverse=True)
    k = _best_prefix([(c, bool(ok)) for c, ok in pairs], target_accuracy, min_support)

    threshold = None
    if k > 0:
        threshold = pairs[k - 1][0]

    kept = pairs[:k]
    accuracy = None
    if kept:
        accuracy = sum(1 for _, ok in kept if ok) / len(kept)

    return {
        "threshold": threshold,
        "kept_count": k,
        "kept_fraction": k / max(len(pairs), 1),
        "kept_accuracy": accuracy,
    }
