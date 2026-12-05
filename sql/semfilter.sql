-- semfilter: tables and SQL functions for the three-tier semantic filter.
--
-- Run after sql/setup.sql:
--   Get-Content sql/semfilter.sql | docker exec -i cmsc724-project-db psql -v ON_ERROR_STOP=1 -U postgres -d semantic_filter
--
-- Safe to re-run: tables use IF NOT EXISTS and functions use CREATE OR REPLACE.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS plpython3u;

-- ---------------------------------------------------------------------------
-- Calibrated thresholds, one row per predicate (written by calibrate.py).
--   tier1_score_type: 'raw', 'contrastive', or NULL (Tier 1 off)
--   small_threshold_*: NULL = use semfilter.default_small_threshold,
--                      1.01 = calibration could not reach the target, so
--                             every Tier 2 answer is escalated.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sf_thresholds (
    predicate                  TEXT PRIMARY KEY,
    negated_predicate          TEXT,
    tier1_score_type           TEXT CHECK (tier1_score_type IN ('raw', 'contrastive')),
    tier1_accept               DOUBLE PRECISION,
    tier1_reject               DOUBLE PRECISION,
    small_threshold_logprob    DOUBLE PRECISION,
    small_threshold_verbalized DOUBLE PRECISION,
    notes                      TEXT,
    calibrated_at              TIMESTAMPTZ DEFAULT now()
);

-- Model answers, so the same (model, predicate, text) is never asked twice.
CREATE TABLE IF NOT EXISTS sf_answer_cache (
    model          TEXT NOT NULL,
    method         TEXT NOT NULL,
    batched        BOOLEAN NOT NULL,
    predicate_md5  TEXT NOT NULL,
    text_md5       TEXT NOT NULL,
    p_true         DOUBLE PRECISION NOT NULL,
    created_at     TIMESTAMPTZ DEFAULT now(),
    PRIMARY KEY (model, method, batched, predicate_md5, text_md5)
);

-- Embeddings of predicates and of texts that had no stored embedding.
CREATE TABLE IF NOT EXISTS sf_embedding_cache (
    model      TEXT NOT NULL,
    text_md5   TEXT NOT NULL,
    embedding  VECTOR(384) NOT NULL,
    PRIMARY KEY (model, text_md5)
);

-- One row per real model call (cache hits are not calls).
CREATE TABLE IF NOT EXISTS sf_llm_calls (
    id             BIGSERIAL PRIMARY KEY,
    run_id         TEXT NOT NULL,
    created_at     TIMESTAMPTZ DEFAULT clock_timestamp(),
    tier           INT NOT NULL,
    model          TEXT NOT NULL,
    method         TEXT NOT NULL,
    batch_size     INT NOT NULL,
    prompt_tokens  INT,
    output_tokens  INT,
    seconds        DOUBLE PRECISION,
    est_cost_usd   DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS sf_llm_calls_run ON sf_llm_calls (run_id);

-- One row per sem_filter decision.
CREATE TABLE IF NOT EXISTS sf_decisions (
    id             BIGSERIAL PRIMARY KEY,
    run_id         TEXT NOT NULL,
    created_at     TIMESTAMPTZ DEFAULT clock_timestamp(),
    plan           TEXT NOT NULL,
    method         TEXT NOT NULL,
    predicate      TEXT NOT NULL,
    text_md5       TEXT NOT NULL,
    label          BOOLEAN NOT NULL,
    tier           INT NOT NULL,
    tier1_score    DOUBLE PRECISION,
    small_p_true   DOUBLE PRECISION,
    small_cached   BOOLEAN,
    large_p_true   DOUBLE PRECISION,
    large_cached   BOOLEAN,
    seconds        DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS sf_decisions_run ON sf_decisions (run_id);

-- ---------------------------------------------------------------------------
-- The SQL functions.
--
-- VOLATILE: results depend on settings and external models, and the
--           function writes to the cache/log tables.
-- COST 10000: tells the planner each call is very expensive (the default
--           for a function is 100), so cheap conditions in the same WHERE
--           clause are evaluated first. See experiments/planner.py.
-- ---------------------------------------------------------------------------

CREATE OR REPLACE FUNCTION sem_filter(content TEXT, predicate TEXT, embedding VECTOR DEFAULT NULL)
RETURNS BOOLEAN
LANGUAGE plpython3u
VOLATILE
COST 10000
AS $$
from semfilter import pg
return pg.sem_filter(plpy, GD, content, predicate, embedding)
$$;

CREATE OR REPLACE FUNCTION sem_filter_batch(contents TEXT[], predicate TEXT, embeddings TEXT[] DEFAULT NULL)
RETURNS BOOLEAN[]
LANGUAGE plpython3u
VOLATILE
COST 10000
AS $$
from semfilter import pg
return pg.sem_filter_batch(plpy, GD, contents, predicate, embeddings)
$$;

-- Helper: show the current semfilter settings.
CREATE OR REPLACE FUNCTION sem_filter_settings()
RETURNS TABLE (name TEXT, value TEXT)
LANGUAGE plpython3u
AS $$
from semfilter import pg
settings = pg.read_settings(plpy, GD)
return [(key, str(settings[key])) for key in sorted(settings)]
$$;
