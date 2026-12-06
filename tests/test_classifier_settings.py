import pytest

from fakes import FakeClient
from semfilter.classifier import classify, classify_batch
from semfilter.prompts import batch_prompt, shorten, single_prompt
from semfilter.settings import load_settings


def test_classify_logprob_reads_token_probability():
    client = FakeClient({"great film": 0.8})
    judgment = classify(client, "small", "a great film", "positive?", "logprob")
    assert judgment.p_true == pytest.approx(0.8)
    assert judgment.label is True
    assert judgment.confidence == pytest.approx(0.8)


def test_classify_verbalized_uses_stated_confidence():
    client = FakeClient({"awful": 0.1}, verbal_confidence=70)
    judgment = classify(client, "small", "awful", "positive?", "verbalized")
    assert judgment.p_true == pytest.approx(0.3)
    assert judgment.label is False


def test_batch_returns_one_judgment_per_text_in_order_with_one_call():
    client = FakeClient({"good": 0.9, "bad": 0.2})
    texts = ["good one", "bad one", "good two"]
    judgments = classify_batch(client, "small", texts, "positive?", "logprob")
    assert len(client.calls) == 1
    assert [j.label for j in judgments] == [True, False, True]
    assert judgments[0].p_true == pytest.approx(0.9)
    # Cost of the single call is split evenly across the three items.
    assert sum(j.prompt_tokens for j in judgments) == pytest.approx(150)
    assert all(j.batch_size == 3 for j in judgments)


def test_batch_verbalized():
    client = FakeClient({"good": 0.9, "bad": 0.2}, verbal_confidence=80)
    judgments = classify_batch(client, "small", ["good", "bad"], "positive?", "verbalized")
    assert [j.p_true for j in judgments] == [pytest.approx(0.8), pytest.approx(0.2)]


def test_batch_falls_back_when_a_line_is_missing():
    class DroppingClient(FakeClient):
        def generate(self, *args, **kwargs):
            result = super().generate(*args, **kwargs)
            result["text"] = "\n".join(result["text"].splitlines()[:-1])
            return result

    judgments = classify_batch(DroppingClient({"good": 0.9}), "small", ["good", "good", "good"], "p", "logprob")
    assert [j.p_true for j in judgments] == [1.0, 1.0, None]
    assert judgments[2].parsed is False


def test_prompts_contain_predicate_and_shortened_text():
    long_text = "word " * 1000
    prompt = single_prompt(long_text, "Is it long?", max_chars=50)
    assert "Statement: Is it long?" in prompt
    assert len(prompt) < 400
    assert shorten("a   b\n c", 100) == "a b c"
    assert "Text 2: second" in batch_prompt(["first", "second"], "p")


def test_settings_overrides_and_types(monkeypatch):
    monkeypatch.setenv("SEMFILTER_BATCH_SIZE", "4")
    settings = load_settings({"use_cache": "off", "tiers": "small", "run_id": None})
    assert settings["batch_size"] == 4
    assert settings["use_cache"] is False
    assert settings["tiers"] == "small"
    assert settings["run_id"] == "default"


@pytest.mark.parametrize("overrides", [
    {"tiers": "everything"},
    {"confidence_method": "vibes"},
    {"batch_size": "0"},
    {"not_a_setting": "1"},
])
def test_settings_rejects_bad_values(overrides):
    with pytest.raises(ValueError):
        load_settings(overrides)
