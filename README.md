# LLM Cascade-Based Semantic Filtering in PostgreSQL

CMSC724 – Database Management Systems

`sem_filter(text, predicate)` is a SQL function that returns TRUE if a
piece of text satisfies a plain-English predicate:

```sql
SELECT id, text
FROM sf_items
WHERE sem_filter(text, 'The message is spam, such as an advertisement, prize offer, or scam.');
```

It runs inside PostgreSQL (PL/Python) and answers each row with a three-tier
**cascade**, so the expensive model is only used when the cheap ones are not
sure:

1. **Tier 1: embeddings + pgvector.** A similarity score with calibrated
   accept/reject thresholds. No LLM call.
2. **Tier 2: small LLM** (`llama3.2:3b` via Ollama) plus a confidence
   score. Rows below the calibrated confidence threshold move on.
3. **Tier 3: large LLM** (`llama3:latest`, 8B). Its answer is final.

It also has an answer cache, a batched version (`sem_filter_batch`) and
per-session settings (`SET semfilter.tiers = 'full'`, ...).

* How it works: [docs/architecture.md](docs/architecture.md)
* What we measured and how: [docs/experiments.md](docs/experiments.md)
* All results and what they mean: [docs/results.md](docs/results.md)

## Main results

Replayed results are based on 800 test rows (200 from each of IMDB, AG News, Emotion
and SMS Spam). **REPLAYED** means each model answered each row once and we
ran the saved answers through the same routing code the SQL function uses.
**LIVE** means real SQL queries on a smaller slice. See
[docs/experiments.md](docs/experiments.md#two-kinds-of-numbers-replayed-and-live).

| plan (REPLAYED, logprob confidence) | F1 | rows decided by Tier 1 / 2 / 3 | est. cost vs large-only | model time vs large-only |
|---|---:|---|---:|---:|
| large only (baseline) | 0.779 | 0 / 0 / 800 | 1.00 | 1.00 |
| small only | 0.579 | 0 / 800 / 0 | 0.33 | 0.17 |
| small → large | 0.753 | 0 / 313 / 487 | 1.04 | 0.83 |
| tier1 → large | 0.775 | 365 / 0 / 435 | 0.64 | 0.60 |
| **full cascade** | **0.765** | 365 / 114 / 321 | **0.74** | **0.58** |

Findings from the replayed experiments:

* In the replay, the full cascade keeps F1 within 0.014 of large-only
  while cutting estimated cost by about a quarter and model time by about
  40%. The live experiments below show how hardware affects query execution time.
* **Most of the saving comes from Tier 1, not from the small model.**
  `tier1 → large` (no small model) has higher F1 than the full cascade and
  is even cheaper by our token-price estimate. The small model only pays off
  in model *time*, because it is much faster per call than the large one.
* `small → large` without Tier 1 costs **more** than large-only: the small
  model runs on every row, and 61% of rows go to the large model anyway.
* The small model's confidence is often over-confident (ECE up to 0.22),
  and on SMS Spam the Tier 2 threshold fit on dev did not reach its accuracy
  target on test (0.72 vs 0.90). Tier 1 also missed its 0.95 precision
  target on test for IMDB (0.80).
* Verbalized confidence ("CONFIDENCE: 0-100") gave slightly higher F1 than
  token log-probabilities in the full cascade (0.773 vs 0.765), but only
  because it escalated many more rows: its threshold was "always escalate"
  for two of the four datasets.
* The "cost" column uses assumed token prices (see
  [docs/experiments.md](docs/experiments.md)); only the ratio matters. The
  "model time" column is measured on our CPU and does not depend on prices.

LIVE results (80-row slice, real SQL queries, see
[docs/results.md](docs/results.md)):

* On the original 8 GB CPU laptop, the full cascade took 1,913 s compared
  to 1,452 s for the large LLM alone (32% longer). We suspect that repeatedly
  loading and unloading the LLMs contributed to the increased execution time.
* On the second laptop (reported 16 GB RAM), the full cascade took 43.51 s
  compared to 114.68 s for the large LLM alone. Query execution time
  decreased by 62.1% and estimated inference costs decreased by 31.1%.
  Both configurations achieved 81.25% classification accuracy. F1 scores
  were 0.754 for the full cascade and 0.762 for the large LLM alone.
  Large LLM calls decreased from 80 to 35.
* Caching reduced execution time for the repeated query from 43.51 s to
  0.27 s without additional model calls.
* Batching reduced execution time to 34.84 s, but F1 decreased to 0.657.
* These results suggest that the hardware environment can affect the
  efficiency of semantic filtering. We have not isolated the effect of RAM
  from other hardware differences.

* `COST 10000` makes PostgreSQL run cheap conditions in the same `WHERE`
  clause first (19 instead of 40 `sem_filter` calls), and `LIMIT` stops
  early. But PostgreSQL still runs `sem_filter` *before* a join that would
  remove most rows. Only rewriting the query fixed that (40 → 3 calls).

## Repository layout

```text
semfilter/        Python package used by PostgreSQL (standard library only)
sql/semfilter.sql tables + sem_filter / sem_filter_batch SQL functions
scripts/          load_data.py (datasets -> PostgreSQL), smoke_ollama.py
experiments/      collect, calibrate, replay, live, planner, plots, run_all
experiments/logs/ saved model answers (answers.jsonl) and live run log
experiments/results/  result CSVs and figures/
data/             the fixed dev/test samples (CSV) and negated predicates
tests/            pytest tests with a fake LLM (no Ollama or Docker needed)
docs/             architecture, experiments, results
prototype/        the earlier checkpoint scripts, kept for reference
```

## Setup (Windows PowerShell)

You need Docker Desktop (running), Python 3.11+, Git and
[Ollama](https://ollama.com) (running).

### 1. Get the models

```powershell
ollama pull llama3.2:3b
ollama pull llama3:latest
ollama pull all-minilm
```

`all-minilm` is the embedding model (384 dimensions, about 45 MB).

### 2. Python environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/smoke_ollama.py    # checks that Ollama answers
```

### 3. Start PostgreSQL

```powershell
docker compose up -d --build
docker ps
```

This builds a small image on top of `pgvector/pgvector:pg17` that adds
PL/Python, and starts the container `cmsc724-project-db` on
`127.0.0.1:5433` (database `semantic_filter`; see the local Docker Compose configuration). The container reaches
Ollama on your machine at `http://host.docker.internal:11434`.

### 4. Create the functions and load the data

```powershell
Get-Content sql/semfilter.sql | docker exec -i cmsc724-project-db psql -v ON_ERROR_STOP=1 -U postgres -d semantic_filter
python scripts/load_data.py load
```

`load_data.py` uses the saved samples in `data/` if they exist (they are in
the repo), loads them into `sf_items` and computes their embeddings with
Ollama.

### 5. Try it

```powershell
docker exec -it cmsc724-project-db psql -U postgres -d semantic_filter
```

```sql
SET semfilter.tiers = 'small';          -- quick: small model only
SELECT id, left(text, 60)
FROM sf_items
WHERE dataset = 'sms_spam' AND split = 'test'
  AND id <= 1010                        -- only the first 10 test rows
  AND sem_filter(text, (SELECT predicate FROM sf_datasets WHERE dataset = 'sms_spam'));

SELECT * FROM sem_filter_settings();
SELECT tier, count(*) FROM sf_decisions GROUP BY tier;
```

For the full cascade, first fill `sf_thresholds` by running
`python experiments/calibrate.py` (it uses the saved answers in
`experiments/logs/`, so no new model calls except for embeddings), then
`SET semfilter.tiers = 'full';`.

### 6. Run the tests

```powershell
python -m pytest
```

The tests use a fake LLM and a fake PL/Python object, so they need neither
Ollama nor Docker.

### 7. Reproduce the experiments

```powershell
python experiments/run_all.py --quick   # a check that everything runs (1-2 hours on CPU)
python experiments/run_all.py           # the real thing (about a day on our CPU laptop)
```

Every long step is resumable: stop it and run it again, and finished work is
kept. See [docs/experiments.md](docs/experiments.md) for each step.

## Limitations

See [docs/results.md](docs/results.md#limitations) for the full list. In
short: 200 test rows per dataset, two machines with different hardware and one live run per configuration, assumed token
prices, two of the "negated predicates" are contrasts rather than true
negations, and the large model itself is weak on the Emotion predicate
(F1 0.47), so the cascade cannot do better than that there.
