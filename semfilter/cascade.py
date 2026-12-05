"""The three-tier routing logic.

This module does not call Ollama or the database itself. The caller passes
in functions that produce small-model and large-model Judgments. That lets
the SAME routing code run in three places:

    * inside PostgreSQL (semfilter.pg, live LLM calls + cache)
    * offline replay over logged answers (experiments/replay.py)
    * unit tests with a fake LLM

Routing for one item:

    Tier 1  if the plan includes Tier 1 and thresholds exist:
                score >= accept -> TRUE,  score <= reject -> FALSE
    Tier 2  if the plan includes Tier 2: ask the small model.
                If Tier 3 is not in the plan, its answer is final.
                Otherwise keep it only if confidence >= small_threshold.
    Tier 3  ask the large model; its answer is final.
"""

from dataclasses import dataclass, field

from .calibration import tier1_decide
from .settings import TIER_PLANS


@dataclass
class Thresholds:
    """Calibrated thresholds for one predicate (one row of sf_thresholds)."""

    # "raw" = cos(text, predicate)
    # "contrastive" = cos(text, predicate) - cos(text, negated predicate)
    # None = Tier 1 switched off for this predicate
    score_type: str = None
    accept: float = None
    reject: float = None
    negated_predicate: str = None

    # Tier 2 confidence threshold per confidence method. A missing key means
    # "use the default". A value of None means calibration could not reach
    # the target accuracy, so every Tier 2 answer is escalated.
    small_threshold: dict = field(default_factory=dict)

    def tier1_enabled(self):
        if self.score_type is None:
            return False
        return self.accept is not None or self.reject is not None

    def small_threshold_for(self, method, default):
        if method in self.small_threshold:
            return self.small_threshold[method]
        return default


@dataclass
class Decision:
    label: bool
    tier: int                  # 1, 2 or 3: which tier gave the final answer
    tier1_score: float = None
    small: object = None       # Judgment or None
    large: object = None       # Judgment or None


def tier1_score(score_type, similarity, negated_similarity):
    """Combine cosine similarities into the Tier 1 score."""
    if score_type == "contrastive":
        if similarity is None or negated_similarity is None:
            return None
        return similarity - negated_similarity
    return similarity


def decide_many(plan, scores, thresholds, method, judge_small, judge_large,
                default_small_threshold=0.9):
    """Route a list of items through the cascade, tier by tier.

    plan          one of settings.TIER_PLANS
    scores        Tier 1 score per item (None if unavailable)
    thresholds    a Thresholds object
    method        "logprob" or "verbalized" (picks the Tier 2 threshold)
    judge_small   function(list of item indexes) -> list of Judgments
    judge_large   function(list of item indexes) -> list of Judgments

    Each judge function is called at most once, with all the items that
    reach that tier, so callers can batch the LLM calls.

    Returns a list of Decisions in the same order as `scores`.
    """
    tiers = TIER_PLANS[plan]
    count = len(scores)
    decisions = [None] * count
    pending = list(range(count))

    # ---- Tier 1: embeddings ----
    if 1 in tiers and thresholds.tier1_enabled():
        still_pending = []
        for index in pending:
            answer = tier1_decide(scores[index], thresholds.accept, thresholds.reject)
            if answer is None:
                still_pending.append(index)
            else:
                decisions[index] = Decision(label=answer, tier=1, tier1_score=scores[index])
        pending = still_pending

    # ---- Tier 2: small LLM ----
    small_results = {}
    if 2 in tiers and pending:
        judgments = judge_small(pending)
        small_threshold = thresholds.small_threshold_for(method, default_small_threshold)
        small_is_final = 3 not in tiers

        still_pending = []
        for index, judgment in zip(pending, judgments):
            small_results[index] = judgment
            keep = small_is_final
            if not keep and small_threshold is not None and judgment.parsed:
                keep = judgment.confidence >= small_threshold
            if keep:
                decisions[index] = Decision(
                    label=judgment.label,
                    tier=2,
                    tier1_score=scores[index],
                    small=judgment,
                )
            else:
                still_pending.append(index)
        pending = still_pending

    # ---- Tier 3: large LLM ----
    if pending:
        judgments = judge_large(pending)
        for index, judgment in zip(pending, judgments):
            decisions[index] = Decision(
                label=judgment.label,
                tier=3,
                tier1_score=scores[index],
                small=small_results.get(index),
                large=judgment,
            )

    return decisions


def decide_one(plan, score, thresholds, method, judge_small, judge_large,
               default_small_threshold=0.9):
    """Convenience wrapper for a single item.

    judge_small / judge_large here take no arguments and return one Judgment.
    """
    decisions = decide_many(
        plan,
        [score],
        thresholds,
        method,
        lambda indexes: [judge_small()],
        lambda indexes: [judge_large()],
        default_small_threshold,
    )
    return decisions[0]


def cosine_similarity(a, b):
    """Plain-Python cosine similarity (used offline; SQL uses pgvector)."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / ((norm_a ** 0.5) * (norm_b ** 0.5))
