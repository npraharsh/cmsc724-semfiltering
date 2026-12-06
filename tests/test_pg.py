"""Tests for the PL/Python glue, using a fake plpy and a fake Ollama client."""

import pytest

import semfilter.pg as pg
from fakes import FakeClient, FakePlpy

PREDICATE = "The text is positive."


@pytest.fixture
def client(monkeypatch):
    fake = FakeClient({"good": 0.97, "meh": 0.6, "bad": 0.02})
    monkeypatch.setattr(pg, "OllamaClient", lambda url, timeout: fake)
    return fake


def thresholds_row(**values):
    row = {
        "negated_predicate": "The text is negative.",
        "tier1_score_type": None,
        "tier1_accept": None,
        "tier1_reject": None,
        "small_threshold_logprob": 0.9,
        "small_threshold_verbalized": None,
    }
    row.update(values)
    return {PREDICATE: row}


def models_called(client):
    return [call["model"] for call in client.calls]


def test_settings_come_from_session(client):
    plpy = FakePlpy(settings={"tiers": "small", "batch_size": "3"})
    settings = pg.read_settings(plpy, {})
    assert settings["tiers"] == "small"
    assert settings["batch_size"] == 3
    assert settings["confidence_method"] == "logprob"


def test_full_cascade_escalates_only_unsure_rows(client):
    plpy = FakePlpy(settings={"tiers": "full"}, thresholds=thresholds_row())
    assert pg.sem_filter(plpy, {}, "good stuff", PREDICATE) is True
    assert models_called(client) == ["llama3.2:3b"]

    assert pg.sem_filter(plpy, {}, "meh stuff", PREDICATE) is True
    assert models_called(client)[1:] == ["llama3.2:3b", "llama3:latest"]
    assert [row[6] for row in plpy.decisions] == [2, 3]   # tier column


def test_cache_prevents_repeat_calls(client):
    plpy = FakePlpy(settings={"tiers": "small"})
    GD = {}
    pg.sem_filter(plpy, GD, "good stuff", PREDICATE)
    pg.sem_filter(plpy, GD, "good stuff", PREDICATE)
    assert len(client.calls) == 1
    assert len(plpy.llm_calls) == 1
    assert len(plpy.decisions) == 2


def test_cache_can_be_switched_off(client):
    plpy = FakePlpy(settings={"tiers": "small", "use_cache": "off"})
    pg.sem_filter(plpy, {}, "good stuff", PREDICATE)
    pg.sem_filter(plpy, {}, "good stuff", PREDICATE)
    assert len(client.calls) == 2


def test_cache_namespace_gives_a_cold_cache(client):
    plpy = FakePlpy(settings={"tiers": "small"})
    pg.sem_filter(plpy, {}, "good stuff", PREDICATE)
    plpy.settings["cache_namespace"] = "experiment-2"
    pg.sem_filter(plpy, {}, "good stuff", PREDICATE)
    assert len(client.calls) == 2


def test_tier1_decides_without_llm(client):
    row = thresholds_row(tier1_score_type="raw", tier1_accept=0.5, tier1_reject=None)
    plpy = FakePlpy(settings={"tiers": "full"}, thresholds=row)
    # The fake embedding of "good ..." is close to the fake embedding of
    # the predicate only if the predicate contains "good"; here we pass an
    # explicit vector equal to the predicate's own embedding.
    predicate_vector, _ = client.embed("all-minilm", [PREDICATE])
    literal = pg.vector_to_text(predicate_vector[0])
    assert pg.sem_filter(plpy, {}, "anything", PREDICATE, literal) is True
    assert client.calls == []
    assert plpy.decisions[0][6] == 1


def test_batch_groups_calls_and_keeps_order(client):
    plpy = FakePlpy(settings={"tiers": "small", "batch_size": "2"})
    texts = ["good a", "bad b", None, "good c"]
    result = pg.sem_filter_batch(plpy, {}, texts, PREDICATE)
    assert result == [True, False, None, True]
    # 3 non-null texts with batch_size 2 -> 2 LLM calls.
    assert len(client.calls) == 2
    assert [row[4] for row in plpy.llm_calls] == [2, 1]   # batch_size column


def test_null_inputs_return_null(client):
    plpy = FakePlpy()
    assert pg.sem_filter(plpy, {}, None, PREDICATE) is None
    assert pg.sem_filter_batch(plpy, {}, None, PREDICATE) is None
