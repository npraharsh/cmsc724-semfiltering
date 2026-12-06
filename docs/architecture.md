# How sem_filter works

This page explains the moving parts. For setup commands see the
[README](../README.md); for what each experiment measures see
[experiments.md](experiments.md).

## The big picture

```text
SELECT ... WHERE sem_filter(text, 'The message is spam.', embedding)
                     │
                     ▼
        PL/Python function (sql/semfilter.sql)
                     │  calls
                     ▼
        semfilter/pg.py  ── reads SET semfilter.* settings
                     │      reads sf_thresholds for this predicate
                     ▼
        semfilter/cascade.py  (routing, shared with replay + tests)
           │
           ├─ Tier 1: pgvector cosine score  ── decided? ─► TRUE / FALSE
           │
           ├─ Tier 2: llama3.2:3b + confidence ── confident? ─► answer
           │
           └─ Tier 3: llama3:latest ─► final answer
                     │
                     ▼
        sf_answer_cache / sf_llm_calls / sf_decisions
```

PostgreSQL runs in Docker. Ollama runs on the Windows host; the container
reaches it at `http://host.docker.internal:11434`. The `semfilter/` folder
is mounted into the container, so PostgreSQL's Python imports the exact same
files you edit. It only uses the Python standard library, so nothing needs
to be pip-installed inside the container.

## The three tiers

**Tier 1: embeddings (no LLM).** Every text has a 384-dimensional
`all-minilm` embedding (stored in `sf_items.embedding`, or computed and
cached in `sf_embedding_cache`). We compute one of two scores with pgvector's
`<=>` (cosine distance) operator:

* `raw` = cos(text, predicate)
* `contrastive` = cos(text, predicate) − cos(text, negated predicate)

The negated predicate is written once by the large model and saved in
`data/negated_predicates.json`. Calibration picks whichever score decides
more dev rows. If `score >= accept` the answer is TRUE; if
`score <= reject` it is FALSE; anything in between moves on. Either
threshold can be missing (that side is off).

**Tier 2: small LLM (`llama3.2:3b`).** The model answers TRUE/FALSE, and we
turn its output into `p_true`, a probability that the answer is TRUE:

* `logprob`: Ollama returns the log-probabilities of the top candidate
  tokens. We compare the probability of the token `TRUE` with that of
  `FALSE`: `p_true = P(TRUE) / (P(TRUE) + P(FALSE))`.
* `verbalized`: the prompt asks for `CONFIDENCE: 0-100` and we parse it.

Confidence is `max(p_true, 1 − p_true)`. If it is at least the calibrated
threshold the small model's answer is kept; otherwise the row is escalated.
An answer we cannot parse is always escalated.

**Tier 3: large LLM (`llama3:latest`, 8B).** Its answer is final. Its
confidence is never used, so it always gets the short one-word prompt.

## Tier plans (`SET semfilter.tiers = ...`)

| plan | tiers used | notes |
|---|---|---|
| `full` | 1 → 2 → 3 | the proposal |
| `small_large` | 2 → 3 | no embeddings |
| `tier1_large` | 1 → 3 | no small model |
| `tier1_small` | 1 → 2 | small model is final |
| `small` | 2 | small model only |
| `large` | 3 | baseline: large model on every row |

## Settings

All settings can be changed per session:

```sql
SET semfilter.tiers = 'full';                -- see table above
SET semfilter.confidence_method = 'logprob'; -- or 'verbalized'
SET semfilter.use_cache = on;                -- reuse earlier answers
SET semfilter.cache_namespace = 'run-7';     -- a new name = an empty cache
SET semfilter.batch_size = 8;                -- texts per prompt in sem_filter_batch
SET semfilter.run_id = 'my-experiment';      -- tag written into the log tables
SELECT * FROM sem_filter_settings();         -- show everything
```

Defaults live in `semfilter/settings.py`. Environment variables
`SEMFILTER_<NAME>` also work (docker-compose uses this for the Ollama URL).

## Tables

| table | what is in it |
|---|---|
| `sf_thresholds` | per predicate: Tier 1 score type and thresholds, Tier 2 thresholds per method. Written by `experiments/calibrate.py`. A Tier 2 threshold of `1.01` means "always escalate" (calibration could not reach the target). |
| `sf_answer_cache` | `p_true` per (model, method, batched?, predicate, text). |
| `sf_embedding_cache` | embeddings of predicates and of texts passed without an embedding. |
| `sf_llm_calls` | one row per real model call: tokens, seconds, estimated cost. Cache hits are not calls. |
| `sf_decisions` | one row per `sem_filter` decision: which tier, the scores, whether the cache was used. |
| `sf_datasets`, `sf_items` | the evaluation data (created by `scripts/load_data.py`). |

## Batching

`sem_filter(text, predicate)` is called by PostgreSQL once per row, so it
can only ask about one text at a time. `sem_filter_batch(texts[], predicate)`
receives a whole array. It runs Tier 1 on all of them, then sends the
undecided ones to the small model `batch_size` at a time in one numbered
prompt ("1: TRUE / 2: FALSE / ..."), then sends the escalated ones to the
large model the same way. A side effect that matters on a low-memory
machine: all small-model work happens before any large-model work, so the
two models are not swapped in and out for every row.

```sql
SELECT d.dataset,
       sem_filter_batch(array_agg(i.text ORDER BY i.id), d.predicate,
                        array_agg(i.embedding::text ORDER BY i.id))
FROM sf_items i JOIN sf_datasets d USING (dataset)
GROUP BY d.dataset, d.predicate;
```

## Cost settings: `VOLATILE COST 10000`

* `VOLATILE` because the answer depends on settings and on external models,
  and the function writes to the cache and log tables.
* `COST 10000` tells the planner a call is about 100 times more expensive
  than an ordinary function (default `COST 100`). PostgreSQL orders the
  conditions inside one `WHERE` clause by estimated cost, so cheap filters
  run first and `sem_filter` sees fewer rows. It does **not** make the
  planner postpone `sem_filter` until after a join; see
  [experiments.md](experiments.md#planner).

## Code map

| file | what it does |
|---|---|
| `semfilter/settings.py` | defaults, tier plans, assumed token prices |
| `semfilter/ollama_client.py` | `generate`, `embed`, `unload` over HTTP (urllib) |
| `semfilter/prompts.py` | prompt templates |
| `semfilter/confidence.py` | log-prob and verbalized parsing → `p_true` |
| `semfilter/classifier.py` | one call per text, or one call per batch |
| `semfilter/calibration.py` | threshold fitting |
| `semfilter/metrics.py` | precision/recall/F1, ECE, cost |
| `semfilter/cascade.py` | routing (used by SQL, replay and tests) |
| `semfilter/pg.py` | PL/Python glue: settings, cache, logging |
| `sql/semfilter.sql` | tables and SQL functions |
