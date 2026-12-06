import pytest

from semfilter import cascade
from semfilter.classifier import Judgment


def make_judge(model, p_values, log):
    """A fake judge: item i gets p_values[i]; records which items it saw."""
    def judge(indexes):
        log.append(list(indexes))
        return [Judgment(model=model, method="logprob", p_true=p_values[i]) for i in indexes]
    return judge


THRESHOLDS = cascade.Thresholds(
    score_type="contrastive", accept=0.2, reject=-0.2,
    small_threshold={"logprob": 0.9},
)

# item:            0     1      2     3     4
SCORES =        [0.5, -0.5,   0.0,  0.0,  0.0]
SMALL_P =       [0.5,  0.5,  0.95, 0.30, None]   # 2 confident, 3 not, 4 unparsed
LARGE_P =       [0.0,  1.0,   0.0,  0.0,  1.0]


def run(plan):
    small_log, large_log = [], []
    decisions = cascade.decide_many(
        plan, SCORES, THRESHOLDS, "logprob",
        make_judge("small", SMALL_P, small_log),
        make_judge("large", LARGE_P, large_log),
    )
    return decisions, small_log, large_log


def test_full_plan_routes_each_item_to_the_right_tier():
    decisions, small_log, large_log = run("full")
    assert [d.tier for d in decisions] == [1, 1, 2, 3, 3]
    assert [d.label for d in decisions] == [True, False, True, False, True]
    # Each judge is called once, with only the items that reached it.
    assert small_log == [[2, 3, 4]]
    assert large_log == [[3, 4]]


def test_large_only_sends_everything_to_tier3():
    decisions, small_log, large_log = run("large")
    assert all(d.tier == 3 for d in decisions)
    assert small_log == []
    assert large_log == [[0, 1, 2, 3, 4]]


def test_small_only_makes_small_answers_final_even_if_unsure():
    decisions, small_log, large_log = run("small")
    assert all(d.tier == 2 for d in decisions)
    assert large_log == []
    # Unparseable answer counts as FALSE.
    assert decisions[4].label is False


def test_small_large_skips_tier1():
    decisions, small_log, large_log = run("small_large")
    assert small_log == [[0, 1, 2, 3, 4]]
    assert large_log == [[0, 1, 3, 4]]


def test_tier1_large_skips_small_model():
    decisions, small_log, large_log = run("tier1_large")
    assert small_log == []
    assert large_log == [[2, 3, 4]]


def test_tier1_off_when_no_thresholds():
    small_log, large_log = [], []
    decisions = cascade.decide_many(
        "full", SCORES, cascade.Thresholds(), "logprob",
        make_judge("small", SMALL_P, small_log),
        make_judge("large", LARGE_P, large_log),
        default_small_threshold=0.9,
    )
    assert all(d.tier in (2, 3) for d in decisions)
    assert small_log == [[0, 1, 2, 3, 4]]


def test_threshold_above_one_escalates_everything():
    limits = cascade.Thresholds(small_threshold={"logprob": 1.01})
    small_log, large_log = [], []
    decisions = cascade.decide_many(
        "small_large", [None] * 3, limits, "logprob",
        make_judge("small", [1.0, 0.0, 1.0], small_log),
        make_judge("large", [0.0, 0.0, 0.0], large_log),
    )
    assert [d.tier for d in decisions] == [3, 3, 3]


def test_decide_one_wrapper():
    decision = cascade.decide_one(
        "full", 0.9, THRESHOLDS, "logprob",
        lambda: pytest.fail("Tier 1 should have decided"),
        lambda: pytest.fail("Tier 1 should have decided"),
    )
    assert decision.tier == 1 and decision.label is True


def test_tier1_score_types():
    assert cascade.tier1_score("raw", 0.6, 0.4) == pytest.approx(0.6)
    assert cascade.tier1_score("contrastive", 0.6, 0.4) == pytest.approx(0.2)
    assert cascade.tier1_score("contrastive", 0.6, None) is None


def test_cosine_similarity():
    assert cascade.cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)
    assert cascade.cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)
    assert cascade.cosine_similarity([0, 0], [1, 1]) == 0.0
