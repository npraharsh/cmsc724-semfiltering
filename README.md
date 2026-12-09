# LLM Cascade-Based Semantic Filtering in PostgreSQL

CMSC724 – Database Management Systems

`sem_filter(text, predicate)` is a SQL function that returns TRUE if a
piece of text satisfies a plain-English predicate:

```sql
SELECT id, text
FROM sf_items
WHERE sem_filter(text, 'The message is spam, such as an advertisement, prize offer, or scam.');
```

It runs inside PostgreSQL (PL/Python) and answers each row with a
three-tier **cascade**, so the expensive model is only used when the cheap
ones are not sure.

## Contents

1. [How it works](#how-it-works)
2. [Results at a glance](#results-at-a-glance)
   * [Replayed ablations (800 test rows)](#replayed-ablations-800-test-rows)
   * [Live SQL runs on two machines](#live-sql-runs-on-two-machines)
   * [Query planner and `COST 10000`](#query-planner-and-cost-10000)
   * [LOTUS baseline](#lotus-baseline)
3. [Where the results are](#where-the-results-are)
4. [Repository layout](#repository-layout)
5. [Setup](#setup-windows-powershell)
6. [Reproducing the experiments](#reproducing-the-experiments)
7. [Running the LOTUS baseline](#running-the-lotus-baseline)
8. [Project timeline](#project-timeline)
9. [Limitations](#limitations)

Detailed write-ups:

* How it works: [docs/architecture.md](docs/architecture.md)
* What we measured and how: [docs/experiments.md](docs/experiments.md)
* All results and what they mean: [docs/results.md](docs/results.md)

## How it works

1. **Tier 1: embeddings + pgvector.** A contrastive similarity score
   (similarity to the predicate minus similarity to its negation) with
   calibrated accept/reject thresholds. No LLM call.
2. **Tier 2: small LLM** (`llama3.2:3b` via Ollama) plus a confidence
   score (token log-probabilities, or a verbalized "CONFIDENCE: 0-100").
   Rows below the calibrated confidence threshold move on.
3. **Tier 3: large LLM** (`llama3:latest`, 8B). Its answer is final.

Around the cascade there is an answer cache (`sf_decisions`), a batched
version (`sem_filter_batch`), per-session settings
(`SET semfilter.tiers = 'full'`, `semfilter.use_cache`, ...) and a logged
record of every model call (`sf_llm_calls`). The function is declared
`VOLATILE COST 10000` so the planner treats it as expensive. Details in
[docs/architecture.md](docs/architecture.md).

## Results at a glance

There are two kinds of numbers (see
[docs/experiments.md](docs/experiments.md#two-kinds-of-numbers-replayed-and-live)):

* **REPLAYED:** each model answered each of the 800 test rows (200 from
  each of IMDB, AG News, Emotion and SMS Spam) once, and the saved answers
  were run through the same routing code the SQL function uses.
* **LIVE:** real SQL queries on an 80-row slice (the first 20 test rows of
  each dataset), timed end to end.

### Replayed ablations (800 test rows)

| plan (logprob confidence) | F1 | rows decided by Tier 1 / 2 / 3 | est. cost vs large-only | model time vs large-only |
|---|---:|---|---:|---:|
| large only (baseline) | 0.779 | 0 / 0 / 800 | 1.00 | 1.00 |
| small only | 0.579 | 0 / 800 / 0 | 0.33 | 0.17 |
| small → large | 0.753 | 0 / 313 / 487 | 1.04 | 0.83 |
| tier1 → large | 0.775 | 365 / 0 / 435 | 0.64 | 0.60 |
| **full cascade** | **0.765** | 365 / 114 / 321 | **0.74** | **0.58** |

* The full cascade keeps F1 within 0.014 of large-only while cutting
  estimated cost by about a quarter and model time by about 40%.
* **Most of the saving comes from Tier 1, not from the small model.**
  `tier1 → large` has higher F1 than the full cascade and is even cheaper
  by our token-price estimate. The small model only pays off in model
  *time*, because it is much faster per call than the large one.
* `small → large` without Tier 1 costs **more** than large-only: the small
  model runs on every row, and 61% of rows go to the large model anyway.
* The small model's log-prob confidence is often over-confident (ECE up to
  0.22). On SMS Spam the Tier 2 threshold fit on dev did not reach its
  accuracy target on test (0.72 vs 0.90), and Tier 1 missed its 0.95
  precision target on IMDB (0.80).
* Verbalized confidence gave slightly higher F1 in the full cascade (0.773
  vs 0.765), but only because it escalated many more rows: its threshold
  was "always escalate" for two of the four datasets.
* "Cost" uses assumed token prices, so only the ratio matters. "Model time"
  is measured (on the 8 GB laptop, where the answers were collected).

Full tables: [docs/results.md §1-3](docs/results.md#1-tier-1-embeddings-alone).

### Live SQL runs on two machines

The same live experiments (`experiments/live.py`) were run on two machines:

* **8 GB laptop:** Windows 10, Intel i5-8250U (4 cores), 8 GB RAM, CPU
  only, December 6, 2026.
* **MacBook:** MacBook Pro with an Apple M1 Pro and 16 GB RAM, December 7,
  2026.

| configuration | 8 GB laptop: time | 8 GB: F1 / acc. | MacBook: time | MacBook: F1 / acc. | small / large calls (8 GB · Mac) |
|---|---:|---|---:|---|---|
| large only | 1,452 s | 0.750 / 80.0% | 114.7 s | 0.762 / 81.3% | 0 / 80 · 0 / 80 |
| full cascade, cold cache | **1,913 s** | 0.754 / 81.3% | **43.5 s** | 0.754 / 81.3% | 48 / 34 · 48 / 35 |
| full cascade, warm cache | 1.6 s | 0.754 / 81.3% | 0.27 s | 0.754 / 81.3% | 0 / 0 · 0 / 0 |
| full cascade, batch size 8 | 1,077 s | 0.657 / 71.3% | 34.8 s | 0.657 / 71.3% | 7 / 5 · 7 / 5 prompts |

* **On the 8 GB laptop the cascade was 32% *slower* than large-only**,
  even though it made 58% fewer large-model calls. The two models do not
  fit in 8 GB together, so Ollama kept swapping them (a large-model call
  took 36.8 s on average inside the cascade vs 18 s alone).
* **On the MacBook the cascade was 62% *faster*** than large-only (43.5 s
  vs 114.7 s), with estimated cost down 31% and the same accuracy. Large
  LLM calls fell from 80 to 35.
* **Caching works on both:** rerunning the same query returned identical
  answers with no model calls (1,913 s → 1.6 s; 43.5 s → 0.27 s).
* **Batching trades accuracy for time.** The batched cascade was faster
  than the row-by-row one on both machines (44% on the 8 GB laptop, 20% on
  the MacBook) but F1 fell from 0.754 to 0.657, because the thresholds were
  calibrated on single-text prompts. Small-model accuracy fell from
  0.74-0.75 (batch 1) to 0.55 (batch 16) on both machines.
* The large-only F1 differs by one row between machines (0.750 vs 0.762),
  which is normal run-to-run variation of the model output.
* We have not isolated *why* the MacBook is so much faster (RAM, CPU,
  Apple-Silicon acceleration in Ollama); see [Limitations](#limitations).

Per-machine tables, per-model timings and batching sizes:
[docs/results.md §4](docs/results.md#4-live-the-real-sql-function-80-row-slice).

### Query planner and `COST 10000`

LIVE, 40 SMS Spam rows, 8 GB laptop:

| question | result |
|---|---|
| Does PostgreSQL run a cheap condition in the same `WHERE` first? | Yes with `COST 10000`: 19 instead of 40 `sem_filter` calls |
| Does `LIMIT` stop early? | Yes: `LIMIT 3` made 7 calls instead of 40 |
| Is `sem_filter` run after a selective join? | **No.** It is pushed below the join (40 calls). Only rewriting the query with a `MATERIALIZED` CTE fixed it (3 calls) |

Details: [docs/results.md §5](docs/results.md#5-query-planner-and-cost-10000).

### LOTUS baseline

`experiments/lotus_baseline.py` runs
[LOTUS](https://github.com/lotus-data/lotus) 1.2.4's `sem_filter` cascade
(helper model `llama3.2:3b` as proxy, `llama3:latest` as oracle) on the
same 800 test rows and predicates. Run on the MacBook on December 9, 2026.
F1 per dataset:

| dataset | our large only | our full cascade | LOTUS cascade | LOTUS: rows sent to large | our full cascade: rows sent to large |
|---|---:|---:|---:|---:|---:|
| imdb | 0.872 | 0.850 | **0.894** | 140 / 200 | 144 / 200 |
| ag_news | 0.893 | 0.875 | **0.943** | 180 / 200 | 35 / 200 |
| emotion | 0.474 | 0.492 | **0.513** | 184 / 200 | 98 / 200 |
| sms_spam | **0.806** | 0.787 | 0.607 | 172 / 200 | 44 / 200 |
| **all 800** | **0.779** | 0.765 | 0.745 | 676 / 800 (+80 sample) | 321 / 800 |

* **Overall our cascade has higher F1 (0.765 vs 0.745) while sending far
  fewer rows to the large model** (40% vs 85%, plus LOTUS's 80 extra
  large-model calls to learn its thresholds). LOTUS also runs the helper
  model on every row.
* LOTUS is better on imdb, ag_news and emotion, but much worse on sms_spam
  (F1 0.607, 73 false positives). LOTUS uses its own prompt, so its large
  model answers differ from ours; its ag_news F1 (0.943) is even above our
  large-only baseline (0.893).
* LOTUS took 1,197 s for 800 rows on the MacBook (1.5 s per row). Our
  live full cascade on the same machine took 0.54 s per row and large-only
  1.43 s per row (80-row slice, so only a rough comparison).
* The LOTUS embedding proxy could only run on imdb (F1 0.882, but its
  learned threshold sent all 200 rows to the large model); the other three
  datasets were skipped because LOTUS takes the square root of negative
  similarity scores.
* Caveat: our numbers are REPLAYED from answers collected on the 8 GB
  laptop; LOTUS's are a live run on the MacBook.

Details: [docs/results.md §6](docs/results.md#6-lotus-baseline). Earlier
smoke tests from the 8 GB laptop are in
[`experiments/results/machines/laptop_8gb_cpu/`](experiments/results/machines/laptop_8gb_cpu/).

## Where the results are

| path | contents |
|---|---|
| `experiments/results/*.csv`, `thresholds.json` | outputs of the latest run of each script (currently: calibration, live runs and LOTUS from the MacBook; answer collection, replay and planner from the 8 GB laptop) |
| `experiments/results/lotus_baseline.csv`, `experiments/logs/lotus_baseline.jsonl` | the LOTUS baseline (MacBook) |
| `experiments/results/figures/` | figures drawn by `experiments/plots.py` |
| [`experiments/results/machines/laptop_8gb_cpu/`](experiments/results/machines/laptop_8gb_cpu/) | frozen copy of the 8 GB laptop's live and calibration outputs, plus the LOTUS smoke tests |
| [`experiments/results/machines/macbook_m1pro_16gb/`](experiments/results/machines/macbook_m1pro_16gb/) | frozen copy of the MacBook's live, calibration and LOTUS outputs |
| `experiments/logs/answers.jsonl` | every saved model answer used by the replay (collected on the 8 GB laptop) |
| `experiments/logs/live_runs.jsonl` | append-only log of every live run on both machines |
| `prototype/results/` | results of the earlier checkpoint prototype |

Rerunning a script overwrites the files directly in `experiments/results/`;
copy them into a new folder under `machines/` first if you want to keep
them. See [experiments/results/machines/README.md](experiments/results/machines/README.md).

## Repository layout

```text
semfilter/          Python package used by PostgreSQL (standard library only)
sql/semfilter.sql   tables + sem_filter / sem_filter_batch SQL functions
scripts/            load_data.py (datasets -> PostgreSQL), smoke_ollama.py
experiments/        collect, calibrate, replay, live, planner, plots, run_all,
                    lotus_baseline
experiments/logs/   saved model answers (answers.jsonl) and the live run log
experiments/results/  result CSVs, figures/ and machines/ (per-machine copies)
data/               the fixed dev/test samples (CSV) and negated predicates
tests/              pytest tests with a fake LLM (no Ollama or Docker needed)
docs/               architecture, experiments, results
prototype/          the earlier checkpoint scripts, kept for reference
requirements.txt        dependencies for everything except LOTUS
requirements-lotus.txt  separate venv for the LOTUS baseline
```

## Setup (Windows PowerShell)

You need Docker Desktop (running), Python 3.11+, Git and
[Ollama](https://ollama.com) (running). On macOS the same steps work with
`source .venv/bin/activate` and `cat` instead of `Get-Content`.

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
`127.0.0.1:5433` (database `semantic_filter`; see `docker-compose.yml`).
The container reaches Ollama on your machine at
`http://host.docker.internal:11434`.

### 4. Create the functions and load the data

```powershell
Get-Content sql/semfilter.sql | docker exec -i cmsc724-project-db psql -v ON_ERROR_STOP=1 -U postgres -d semantic_filter
python scripts/load_data.py load
```

`load_data.py` uses the saved samples in `data/` (they are in the repo),
loads them into `sf_items` and computes their embeddings with Ollama.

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

## Reproducing the experiments

```powershell
python experiments/run_all.py --quick   # a check that everything runs (1-2 hours on CPU)
python experiments/run_all.py           # the real thing (about a day on the 8 GB laptop)
```

Or step by step (each is described in
[docs/experiments.md](docs/experiments.md)):

| step | script | output |
|---|---|---|
| 1 | `experiments/collect_answers.py` | `experiments/logs/answers.jsonl` |
| 2 | `experiments/calibrate.py` | `calibration_*.csv`, `thresholds.json`, `tier1_scores.csv`, `sf_thresholds` |
| 3 | `experiments/replay.py` | `ablation_replayed.csv`, `threshold_sweep_replayed.csv` |
| 4 | `experiments/live.py` (`--force` to redo) | `live_runs.csv`, `experiments/logs/live_runs.jsonl` |
| 5 | `experiments/planner.py` | `planner_live.csv`, `planner_explain.txt` |
| 6 | `experiments/plots.py` | `experiments/results/figures/*.png` |

Every long step is resumable: stop it and run it again, and finished work
is kept.

## Running the LOTUS baseline

`experiments/lotus_baseline.py` runs LOTUS's `sem_filter` cascade on our
800 test rows, with the same predicates and the same Ollama models, so we
can compare it with our cascade. LOTUS has many dependencies, so it gets
its own venv and is not part of `requirements.txt`. The results above were
produced with these steps (the full run took about 20 minutes on the
MacBook).

Steps on a Mac (this assumes the repo, Ollama with `llama3:latest`,
`llama3.2:3b` and `all-minilm`, and Docker already work for you; Docker is
not needed for this part):

1. Get the latest code:
   ```bash
   cd cmsc724-semfiltering
   git checkout main
   git pull
   ```
2. Make a separate venv. LOTUS needs Python **3.10, 3.11 or 3.12**
   (`brew install python@3.12` if you don't have one):
   ```bash
   python3.12 -m venv lotus-env
   source lotus-env/bin/activate
   pip install -r requirements-lotus.txt
   ```
3. Make sure the Ollama app is running (llama icon in the menu bar).
4. Smoke test (20 rows, a few minutes):
   ```bash
   python experiments/lotus_baseline.py --datasets sms_spam --limit 20
   ```
   Red `Provider List: https://docs.litellm.ai/...` lines and "No pricing
   information" warnings are normal (LiteLLM has no prices for local models).
   It is working if it ends with a line like
   `F1 0.xxx  accuracy 0.xxx  helper resolved N  large resolved M  thresholds ...`
   and then `wrote experiments/results/lotus_baseline.csv ...`.
   If it prints `SKIPPED`, stop and go to step 7.
5. Full runs (all 4 datasets, 800 rows). Expect roughly 10-20 minutes each
   on an M1 Pro (an estimate; on the 8 GB Windows laptop, CPU only, the
   20-row smoke test alone took 17 minutes):
   ```bash
   python experiments/lotus_baseline.py                    # helper-model proxy (main result)
   python experiments/lotus_baseline.py --proxy embedding  # optional: embedding proxy
   ```
   The embedding run is expected to print `SKIPPED` for ag_news, emotion
   and sms_spam and only run imdb (see the notes below). That is fine:
   commit the results anyway.
6. Commit **only** the two result files, to a new branch (not `main`):
   ```bash
   git checkout -b lotus-baseline
   git add experiments/results/lotus_baseline.csv experiments/logs/lotus_baseline.jsonl
   git commit -m "Add LOTUS baseline results"
   git push -u origin lotus-baseline
   ```
7. If anything fails, don't try to fix it. Send Harsh the full error
   message (copy everything from the command to the end of the output).

Notes on how the baseline is set up:

* LiteLLM's built-in Ollama providers refuse the `logprobs` option, which
  LOTUS's cascade needs. So the script talks to Ollama's OpenAI-compatible
  endpoint (`http://localhost:11434/v1`), which does return log-probs. The
  script checks this before each run and stops with a clear message if
  they are missing.
* LOTUS 1.2.4's embedding proxy pairs each similarity score with the wrong
  row (it uses the scores in similarity order, not row order). The script
  pre-sorts the rows so scores and rows line up, checks that they do, and
  skips the run with a message if not.
* LOTUS's sampler also takes the square root of each similarity score, so
  any negative score crashes it. With `all-minilm`, 27 ag_news, 23 emotion
  and 58 sms_spam test rows have negative similarity to their instruction,
  so the embedding proxy can only run on imdb. The script skips the other
  three and writes the reason to the log.
* LOTUS learns its thresholds by asking the large model about a 10%
  sample. Those calls are extra large-model calls (`threshold_sample_rows`
  in the CSV).
* Texts are cut to 1500 characters, the same as our `sem_filter`.
* In embedding-proxy rows of the CSV, `resolved_by_helper` (LOTUS's name)
  means "resolved by the embedding scores"; no helper model is called.
* The FAISS index files go to `experiments/logs/lotus_index/`, which is
  git-ignored.

## Project timeline

| date (2026) | what was added |
|---|---|
| checkpoint | `prototype/`: first embedding, classifier and cascade scripts (kept for reference) |
| up to Dec 6 | `sem_filter` / `sem_filter_batch` as PL/Python SQL functions; data loader for four labeled datasets; answer collection and calibration; replayed ablations, live SQL runs and planner experiments; figures and `run_all.py`; pytest tests with a fake LLM; architecture / experiments / results docs. All runs on the 8 GB laptop |
| Dec 7 | calibration and live experiments rerun on the MacBook (M1 Pro, 16 GB); results and per-model timings documented |
| Dec 9 | LOTUS `sem_filter` baseline script; smoke tests on the 8 GB laptop and the full 800-row LOTUS run on the MacBook; per-machine result folders so both machines' results are kept |

## Limitations

See [docs/results.md](docs/results.md#limitations) for the full list. In
short:

* 100 dev and 200 test rows per dataset; differences of 0.01-0.02 F1
  between plans are within noise.
* Live results are single runs on an 80-row slice, on two machines whose
  differences we have not isolated (RAM, CPU, and on the MacBook possibly
  Apple-Silicon acceleration in Ollama, which we did not record).
* Costs use assumed token prices; only the ratios matter.
* Two of the four "negated predicates" are contrasts rather than true
  negations.
* The large model itself is weak on the Emotion predicate (F1 0.47), so
  the cascade cannot do better than that there.
* The LOTUS comparison mixes replayed numbers (ours, 8 GB laptop answers)
  with a live run (LOTUS, MacBook), and LOTUS uses its own prompts.
