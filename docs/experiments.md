# Experiments: what we ran and how

For the numbers see [results.md](results.md). For how `sem_filter` works
inside PostgreSQL see [architecture.md](architecture.md).

## Two kinds of numbers: REPLAYED and LIVE

Every result CSV has a `source` column, and every figure title says which
kind it shows.

* **REPLAYED.** We asked each model about each row **once** and saved the
  answer (`experiments/logs/answers.jsonl`). The replay script then feeds
  those saved answers through the *same* routing code that the SQL function
  uses (`semfilter/cascade.py`). This lets us try every tier plan,
  confidence method and threshold on all 800 test rows without running the
  models again. LLM calls, tokens and seconds are counted from the saved
  answers, so "seconds" means model time only (no database, no HTTP, no
  model loading).
* **LIVE.** Real SQL queries that call `sem_filter` / `sem_filter_batch`
  inside PostgreSQL, which call Ollama. Wall-clock times include everything.
  Because the large model needs about 20-50 seconds per row on our CPU, live
  runs use a small slice (the first 20 test rows of each dataset = 80 rows).

The replayed and live numbers come from the same prompts and models with
temperature 0, so they should agree on labels. Batched prompts are the
exception: they are a different prompt, so they can give different answers.

## Data

`scripts/load_data.py` downloads four labeled datasets from the Hugging Face
datasets-server API (no `datasets` library needed) and keeps a fixed random
sample (seed 724): **100 dev rows + 200 test rows per dataset**. The samples
are saved in `data/*.csv`, so everyone gets the same rows.

| dataset | predicate | positive share (approx.) |
|---|---|---|
| imdb | The review expresses a positive opinion of the movie. | 50% |
| ag_news | The news article is about sports. | 30% |
| emotion | The writer is expressing joy or happiness. | 35% |
| sms_spam | The message is spam, such as an advertisement, prize offer, or scam. | 30% |

Texts longer than 1500 characters are cut (only IMDB reviews are affected).

## Step 1: collect model answers (`experiments/collect_answers.py`)

| phase | model | method | rows |
|---|---|---|---|
| small logprob | llama3.2:3b | logprob | dev + test (1,200) |
| small verbalized | llama3.2:3b | verbalized | dev + test (1,200) |
| large | llama3:latest | logprob prompt (answer only) | test (800) |

The large model is never calibrated (its answer is always final), so it only
needs the test split. Only one model is loaded at a time: with 8 GB of RAM,
having both loaded made the machine swap and every call took minutes.

This step is resumable. Each answer is appended to the log as soon as it
arrives, and a rerun skips what is already there. On our laptop (i5-8250U,
CPU only) the small-model phases took about 2 hours (logprob) and 3 hours
(verbalized), and the large phase about 8 hours.

## Step 2: calibrate on dev (`experiments/calibrate.py`)

**Tier 1.** For each dataset we score every row with both the `raw` and
the `contrastive` score (see architecture.md). We look for an accept
threshold (rows at or above it are TRUE) and a reject threshold (rows at or
below it are FALSE) such that the decided dev rows have **precision of at
least 0.95** on each side, with at least 5 rows per side. Among those, we
pick the thresholds that decide the most dev rows. Then we keep whichever
score type decides more dev rows. Both are reported in
`calibration_tier1.csv`.

**Tier 2.** For each dataset and confidence method we find the lowest
confidence threshold such that the small model's kept dev answers are at
least **90% accurate**. If no threshold reaches 90%, the threshold is set to
1.01, which means "always escalate". We also compute reliability tables and
ECE (expected calibration error: the average gap between stated confidence
and actual accuracy) in `calibration_tier2.csv` and
`calibration_reliability.csv`.

The thresholds are written to `experiments/results/thresholds.json` and to
the `sf_thresholds` table, where `sem_filter` reads them.

## Step 3: replayed ablations (`experiments/replay.py`)

Runs all six tier plans (`full`, `small_large`, `tier1_large`,
`tier1_small`, `small`, `large`) with both confidence methods on all 800
test rows. For each one it reports precision, recall, F1, accuracy, which
tier decided each row, LLM calls, model seconds and estimated cost, plus
cost and seconds relative to the large-only baseline.

It also sweeps the Tier 2 threshold from 0.5 to 1.0 for `small_large` to
show the trade-off between accuracy and the share of rows sent to the large
model (`threshold_sweep_replayed.csv`).

**Estimated cost** uses made-up token prices (in `semfilter/settings.py`),
roughly in line with hosted API prices for 3B and 8B models: $0.06 per
million tokens for the small model and $0.20 for the large one. Only the
*ratio* to large-only matters. We also report the ratio of measured model
seconds, which does not depend on any assumed price.

## Step 4: live SQL runs (`experiments/live.py`)

On the 80-row slice:

| experiment | config | what it does |
|---|---|---|
| end_to_end | `large_row` | `WHERE sem_filter(...)` with `tiers = 'large'`, cold cache |
| end_to_end | `full_row` | same query with `tiers = 'full'`, cold cache |
| cache | `full_row_warm` | `full_row` again, now every answer is cached |
| batching | `small_batch1/4/8/16` | `sem_filter_batch` with the small model only, cache off, batch size 1/4/8/16 |
| batching | `full_batch8` | `sem_filter_batch`, full cascade, batch size 8, cold cache |

"Cold cache" uses a fresh `semfilter.cache_namespace`, so no cached answer
is deleted. Before each config both models are unloaded, so each config
pays its own model-loading time.

## Step 5: planner experiments (`experiments/planner.py`) {#planner}

These check what `COST 10000` on `sem_filter` actually changes in
PostgreSQL's plans. They use 40 sms_spam test rows and the small model only
(to keep them short), each in its own cache namespace. Each experiment
saves the `EXPLAIN` output to `planner_explain.txt`.

| experiment | compares | question |
|---|---|---|
| order | `COST 10000` vs `COST 1` | With `WHERE sem_filter(...) AND length(text) < 80`, does PostgreSQL run the cheap check first? |
| limit | no limit vs `LIMIT 3` | Does `LIMIT` stop calling `sem_filter` once enough rows are found? |
| join | plain join vs `MATERIALIZED` CTE | With a join that keeps only some rows, is `sem_filter` called before or after the join? |

The `COST 1` run changes the function inside a transaction that is rolled
back, so the real function is never left modified.

## Step 6: figures (`experiments/plots.py`)

Draws the PNGs in `experiments/results/figures/` from the CSVs. A figure is
skipped if its CSV does not exist yet.

## Results from more than one machine

The scripts always write to the same files in `experiments/results/`, so a
rerun on another machine overwrites them. Answer collection, replay and the
planner experiments ran on the 8 GB laptop; calibration and the live runs
were repeated on a MacBook (M1 Pro, 16 GB) on December 7, 2026. A frozen
copy of each machine's live and calibration outputs is kept in
`experiments/results/machines/` (see its README). Copy your outputs there
before rerunning if you want to keep them.

## Running everything

```powershell
python experiments/run_all.py          # full run, many hours on CPU
python experiments/run_all.py --quick  # 20 rows per dataset and split, 3-row live slice
```

Quick mode is only a check that everything runs. Its numbers are too noisy
to mean much.
