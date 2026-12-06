"""Glue between PostgreSQL (PL/Python) and the cascade.

The SQL functions in sql/semfilter.sql are one-liners that call into this
module, passing PL/Python's `plpy` object and the `GD` dict (a per-session
dictionary PostgreSQL gives every PL/Python function). Keeping the logic
here means it is ordinary, testable Python.

What happens for each call of sem_filter / sem_filter_batch:
    1. read the session settings (SET semfilter.xxx = ...)
    2. load the thresholds for this predicate from sf_thresholds
    3. Tier 1: compute the similarity score with pgvector (if enabled)
    4. Tier 2 / Tier 3: ask Ollama, using sf_answer_cache when allowed
    5. log every real LLM call (sf_llm_calls) and every decision (sf_decisions)
"""

import hashlib
import time

from . import cascade
from .classifier import Judgment, classify, classify_batch
from .metrics import estimated_cost
from .ollama_client import OllamaClient
from .settings import DEFAULTS, load_settings


def md5(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def vector_to_text(values):
    return "[" + ",".join(repr(float(v)) for v in values) + "]"


# ---------------------------------------------------------------------------
# Prepared statements (created once per database session, stored in GD)
# ---------------------------------------------------------------------------

def _plan(plpy, GD, name, query, types):
    plans = GD.setdefault("semfilter_plans", {})
    if name not in plans:
        plans[name] = plpy.prepare(query, types)
    return plans[name]


def read_settings(plpy, GD):
    """Read all `semfilter.*` session settings in one query."""
    names = list(DEFAULTS.keys())
    columns = []
    for name in names:
        columns.append("current_setting('semfilter." + name + "', true) AS " + name)
    plan = _plan(plpy, GD, "settings", "SELECT " + ", ".join(columns), [])
    row = plpy.execute(plan)[0]

    overrides = {}
    for name in names:
        overrides[name] = row[name]
    return load_settings(overrides)


def read_thresholds(plpy, GD, predicate):
    plan = _plan(
        plpy, GD, "thresholds",
        """
        SELECT negated_predicate, tier1_score_type, tier1_accept, tier1_reject,
               small_threshold_logprob, small_threshold_verbalized
        FROM sf_thresholds
        WHERE predicate = $1
        """,
        ["text"],
    )
    rows = plpy.execute(plan, [predicate])
    if len(rows) == 0:
        return cascade.Thresholds()

    row = rows[0]
    small = {}
    if row["small_threshold_logprob"] is not None:
        small["logprob"] = row["small_threshold_logprob"]
    if row["small_threshold_verbalized"] is not None:
        small["verbalized"] = row["small_threshold_verbalized"]

    return cascade.Thresholds(
        score_type=row["tier1_score_type"],
        accept=row["tier1_accept"],
        reject=row["tier1_reject"],
        negated_predicate=row["negated_predicate"],
        small_threshold=small,
    )


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

def log_call(plpy, GD, settings, tier, model, method, batch_size,
             prompt_tokens, output_tokens, seconds):
    plan = _plan(
        plpy, GD, "log_call",
        """
        INSERT INTO sf_llm_calls
            (run_id, tier, model, method, batch_size,
             prompt_tokens, output_tokens, seconds, est_cost_usd)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
        """,
        ["text", "int", "text", "text", "int", "int", "int", "float8", "float8"],
    )
    cost = estimated_cost(model, prompt_tokens, output_tokens)
    plpy.execute(plan, [
        settings["run_id"], tier, model, method, batch_size,
        int(round(prompt_tokens)), int(round(output_tokens)), seconds, cost,
    ])


def log_decision(plpy, GD, settings, predicate, text_hash, decision, seconds):
    plan = _plan(
        plpy, GD, "log_decision",
        """
        INSERT INTO sf_decisions
            (run_id, plan, method, predicate, text_md5, label, tier,
             tier1_score, small_p_true, small_cached, large_p_true,
             large_cached, seconds)
        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
        """,
        ["text", "text", "text", "text", "text", "bool", "int",
         "float8", "float8", "bool", "float8", "bool", "float8"],
    )

    small = decision.small
    large = decision.large
    plpy.execute(plan, [
        settings["run_id"],
        settings["tiers"],
        settings["confidence_method"],
        predicate,
        text_hash,
        decision.label,
        decision.tier,
        decision.tier1_score,
        None if small is None else small.p_true,
        None if small is None else small.from_cache,
        None if large is None else large.p_true,
        None if large is None else large.from_cache,
        seconds,
    ])


# ---------------------------------------------------------------------------
# Embeddings (Tier 1)
# ---------------------------------------------------------------------------

def get_embeddings(plpy, GD, settings, client, texts):
    """Return pgvector text literals for each text, using sf_embedding_cache."""
    model = settings["embed_model"]
    lookup = _plan(
        plpy, GD, "emb_lookup",
        "SELECT embedding::text AS e FROM sf_embedding_cache WHERE model = $1 AND text_md5 = $2",
        ["text", "text"],
    )
    store = _plan(
        plpy, GD, "emb_store",
        """
        INSERT INTO sf_embedding_cache (model, text_md5, embedding)
        VALUES ($1, $2, $3::vector)
        ON CONFLICT DO NOTHING
        """,
        ["text", "text", "text"],
    )

    results = [None] * len(texts)
    missing = []
    for index, text in enumerate(texts):
        rows = plpy.execute(lookup, [model, md5(text)])
        if len(rows) > 0:
            results[index] = rows[0]["e"]
        else:
            missing.append(index)

    if missing:
        vectors, info = client.embed(model, [texts[i] for i in missing])
        log_call(plpy, GD, settings, 1, model, "embed", len(missing),
                 info["prompt_tokens"], 0, info["seconds"])
        for index, vector in zip(missing, vectors):
            literal = vector_to_text(vector)
            plpy.execute(store, [model, md5(texts[index]), literal])
            results[index] = literal

    return results


def tier1_scores(plpy, GD, settings, client, thresholds, predicate, texts, embeddings):
    """Compute the Tier 1 score of each text using pgvector's <=> operator."""
    if not thresholds.tier1_enabled():
        return [None] * len(texts)

    need = []
    for index, embedding in enumerate(embeddings):
        if embedding is None:
            need.append(index)
    if need:
        computed = get_embeddings(plpy, GD, settings, client, [texts[i] for i in need])
        embeddings = list(embeddings)
        for index, literal in zip(need, computed):
            embeddings[index] = literal

    anchors = [predicate]
    if thresholds.score_type == "contrastive":
        anchors.append(thresholds.negated_predicate or ("It is not true that: " + predicate))
    anchor_vectors = get_embeddings(plpy, GD, settings, client, anchors)

    similarity = _plan(
        plpy, GD, "similarity",
        "SELECT 1 - ($1::vector <=> $2::vector) AS s",
        ["text", "text"],
    )

    scores = []
    for embedding in embeddings:
        positive = plpy.execute(similarity, [embedding, anchor_vectors[0]])[0]["s"]
        negative = None
        if len(anchor_vectors) > 1:
            negative = plpy.execute(similarity, [embedding, anchor_vectors[1]])[0]["s"]
        scores.append(cascade.tier1_score(thresholds.score_type, positive, negative))
    return scores


# ---------------------------------------------------------------------------
# LLM judges with caching (Tier 2 and Tier 3)
# ---------------------------------------------------------------------------

def make_judge(plpy, GD, settings, client, tier, model, method, predicate, texts, batched):
    """Build a function(list of indexes) -> list of Judgments for one model."""
    lookup = _plan(
        plpy, GD, "ans_lookup",
        """
        SELECT p_true FROM sf_answer_cache
        WHERE model = $1 AND method = $2 AND batched = $3
          AND predicate_md5 = $4 AND text_md5 = $5
        """,
        ["text", "text", "bool", "text", "text"],
    )
    store = _plan(
        plpy, GD, "ans_store",
        """
        INSERT INTO sf_answer_cache
            (model, method, batched, predicate_md5, text_md5, p_true)
        VALUES ($1, $2, $3, $4, $5, $6)
        ON CONFLICT DO NOTHING
        """,
        ["text", "text", "bool", "text", "text", "float8"],
    )
    cache_key = predicate
    if settings["cache_namespace"]:
        cache_key = settings["cache_namespace"] + "|" + predicate
    predicate_hash = md5(cache_key)
    batch_size = settings["batch_size"] if batched else 1

    def judge(indexes):
        results = {}
        missing = []

        for index in indexes:
            if settings["use_cache"]:
                rows = plpy.execute(lookup, [model, method, batched, predicate_hash, md5(texts[index])])
                if len(rows) > 0:
                    results[index] = Judgment(
                        model=model, method=method,
                        p_true=rows[0]["p_true"], from_cache=True,
                    )
                    continue
            missing.append(index)

        for start in range(0, len(missing), batch_size):
            chunk = missing[start:start + batch_size]
            chunk_texts = [texts[i] for i in chunk]
            if batched:
                judgments = classify_batch(client, model, chunk_texts, predicate, method,
                                           settings["max_text_chars"])
            else:
                judgments = [classify(client, model, chunk_texts[0], predicate, method,
                                      settings["max_text_chars"])]

            log_call(
                plpy, GD, settings, tier, model, method, len(chunk),
                sum(j.prompt_tokens for j in judgments),
                sum(j.output_tokens for j in judgments),
                sum(j.seconds for j in judgments),
            )

            for index, judgment in zip(chunk, judgments):
                results[index] = judgment
                # Unparseable answers are not cached, so they are retried.
                if settings["use_cache"] and judgment.parsed:
                    plpy.execute(store, [model, method, batched, predicate_hash,
                                         md5(texts[index]), judgment.p_true])

        return [results[index] for index in indexes]

    return judge


# ---------------------------------------------------------------------------
# Entry points used by the SQL functions
# ---------------------------------------------------------------------------

def run(plpy, GD, texts, predicate, embeddings, batched):
    settings = read_settings(plpy, GD)
    client = OllamaClient(settings["ollama_url"], settings["timeout"])
    thresholds = read_thresholds(plpy, GD, predicate)

    start = time.perf_counter()
    plan_tiers = settings["tiers"]
    method = settings["confidence_method"]

    if 1 in cascade.TIER_PLANS[plan_tiers]:
        scores = tier1_scores(plpy, GD, settings, client, thresholds, predicate, texts, embeddings)
    else:
        scores = [None] * len(texts)

    judge_small = make_judge(plpy, GD, settings, client, 2, settings["small_model"],
                             method, predicate, texts, batched)
    # The large model's confidence is never used (its answer is final), so
    # it always uses the cheaper one-word prompt.
    judge_large = make_judge(plpy, GD, settings, client, 3, settings["large_model"],
                             "logprob", predicate, texts, batched)

    decisions = cascade.decide_many(
        plan_tiers, scores, thresholds, method, judge_small, judge_large,
        settings["default_small_threshold"],
    )

    seconds_each = (time.perf_counter() - start) / max(len(texts), 1)
    for text, decision in zip(texts, decisions):
        log_decision(plpy, GD, settings, predicate, md5(text), decision, seconds_each)

    return [decision.label for decision in decisions]


def sem_filter(plpy, GD, content, predicate, embedding=None):
    if content is None or predicate is None:
        return None
    return run(plpy, GD, [content], predicate, [embedding], batched=False)[0]


def sem_filter_batch(plpy, GD, contents, predicate, embeddings=None):
    if contents is None or predicate is None:
        return None
    if embeddings is None:
        embeddings = [None] * len(contents)
    if len(embeddings) != len(contents):
        plpy.error("sem_filter_batch: texts and embeddings must have the same length")

    # NULL texts get a NULL answer; everything else goes through the cascade.
    positions = [i for i, text in enumerate(contents) if text is not None]
    labels = run(
        plpy, GD,
        [contents[i] for i in positions],
        predicate,
        [embeddings[i] for i in positions],
        batched=True,
    )
    output = [None] * len(contents)
    for position, label in zip(positions, labels):
        output[position] = label
    return output
