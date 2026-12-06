import math

import pytest

from semfilter import confidence as conf


def test_p_true_normalises_true_and_false_mass():
    top = [
        {"token": "TRUE", "logprob": math.log(0.6)},
        {"token": "FALSE", "logprob": math.log(0.2)},
        {"token": "Maybe", "logprob": math.log(0.2)},
    ]
    assert conf.p_true_from_top_logprobs(top) == pytest.approx(0.75)


def test_p_true_adds_up_token_variants():
    top = [
        {"token": "TRUE", "logprob": math.log(0.4)},
        {"token": " true", "logprob": math.log(0.1)},
        {"token": "FALSE", "logprob": math.log(0.5)},
    ]
    assert conf.p_true_from_top_logprobs(top) == pytest.approx(0.5)


def test_p_true_is_none_without_answer_words():
    assert conf.p_true_from_top_logprobs([{"token": "Hello", "logprob": -0.1}]) is None


def test_answer_positions_finds_each_answer_in_order():
    logprobs = [
        {"token": "1", "logprob": 0.0, "top_logprobs": []},
        {"token": "TRUE", "logprob": math.log(0.9),
         "top_logprobs": [{"token": "TRUE", "logprob": math.log(0.9)},
                          {"token": "FALSE", "logprob": math.log(0.1)}]},
        {"token": "2", "logprob": 0.0, "top_logprobs": []},
        {"token": "FALSE", "logprob": math.log(0.7), "top_logprobs": []},
    ]
    positions = conf.answer_positions(logprobs)
    assert positions[0] == pytest.approx(0.9)
    # No alternatives listed: falls back to the chosen token's probability.
    assert positions[1] == pytest.approx(0.3)


@pytest.mark.parametrize("text, expected", [
    ("ANSWER: TRUE\nCONFIDENCE: 80", 0.8),
    ("ANSWER: FALSE\nCONFIDENCE: 90", 0.1),
    ("answer: **true**\nconfidence: 100", 1.0),
    ("ANSWER: TRUE", 0.5),                      # missing confidence = unsure
    ("ANSWER: FALSE\nCONFIDENCE: 20", 0.5),     # <50 is treated as unsure
    ("I think it is TRUE", 0.5),
])
def test_parse_verbalized(text, expected):
    assert conf.parse_verbalized(text) == pytest.approx(expected)


def test_parse_verbalized_without_answer():
    assert conf.parse_verbalized("I cannot decide.") is None


def test_parse_batch_labels_handles_missing_and_out_of_order_lines():
    text = "2: FALSE\n1: TRUE\n7: TRUE\nsome chatter"
    assert conf.parse_batch_labels(text, 3) == [1.0, 0.0, None]


def test_parse_batch_verbalized():
    text = "1: TRUE, 70\n2: FALSE, 95\n3: TRUE"
    values = conf.parse_batch_verbalized(text, 3)
    assert values[0] == pytest.approx(0.7)
    assert values[1] == pytest.approx(0.05)
    assert values[2] == pytest.approx(0.5)


def test_confidence_of():
    assert conf.confidence_of(0.2) == pytest.approx(0.8)
    assert conf.confidence_of(None) == 0.0
