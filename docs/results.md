# Results

Every number below is either **REPLAYED** (saved model answers fed
through the routing code, all 800 test rows) or **LIVE** (real SQL queries,
smaller slice). [experiments.md](experiments.md) explains both. The CSVs
are in `experiments/results/` and the figures in
`experiments/results/figures/`.

Two machines were used:

* **8 GB laptop** (all REPLAYED results, the planner experiments and the
  first LIVE runs): Windows 10, Intel i5-8250U (4 cores), 8 GB RAM, no GPU
  used, Ollama 0.40.21. `llama3.2:3b` took about 6 s per call,
  `llama3:latest` about 22 s on short texts and about 50 s on IMDB reviews.
* **MacBook** (calibration and LIVE runs repeated on December 7, 2026):
  MacBook Pro, Apple M1 Pro, 16 GB RAM.

Each machine's live and calibration outputs are kept in
`experiments/results/machines/` ([README](../experiments/results/machines/README.md)).
The calibration on the two machines differs only in the 5th-6th decimal of
the embedding scores, so sections 1 and 2 hold for both.

## 1. Tier 1: embeddings alone

![Tier 1 coverage](../experiments/results/figures/tier1_coverage.png)

Thresholds were fit on dev for 0.95 precision. "Coverage" is the share of
test rows Tier 1 decides on its own.

| dataset | raw: coverage | raw: test precision | contrastive: coverage | contrastive: test precision |
|---|---:|---:|---:|---:|
| imdb | 0% | – | 22% | 0.80 |
| ag_news | 9.5% | 0.95 | 71% | 0.94 |
| emotion | 0% | – | 31% | 0.90 |
| sms_spam | 49% | 0.97 | 58.5% | 0.92 |

* The **contrastive score** (similarity to the predicate minus similarity
  to its negation) won on all four datasets and was used everywhere.
  The raw score could not decide a single IMDB or Emotion row at 0.95
  precision. This matches what the checkpoint saw: raw similarity measures
  topic, not whether the text *agrees* with the predicate.
* Test precision is **below the 0.95 target** on three datasets, and well
  below it on IMDB (0.80). The dev sets are small (100 rows), so a
  threshold that is exactly right on dev is often a bit too loose on test.
* For AG News and Emotion, the "negated" predicates the large model wrote
  are really *contrasts* ("about politics", "expressing despair"), not
  negations ("not about sports", "not expressing joy"). They worked, but
  they are not what the design describes.

## 2. Tier 2: is the small model's confidence trustworthy?

![Reliability](../experiments/results/figures/reliability.png)

On each dataset we fit a confidence threshold on dev so that the answers the
small model keeps are at least 90% accurate.

| dataset | method | small accuracy (test) | ECE (test) | threshold | kept on test | kept accuracy (test) |
|---|---|---:|---:|---:|---:|---:|
| imdb | logprob | 0.70 | 0.09 | 0.948 | 14% | 0.93 |
| imdb | verbalized | 0.76 | 0.09 | always escalate | 0% | – |
| ag_news | logprob | 0.79 | 0.18 | 0.990 | 60% | 0.96 |
| ag_news | verbalized | 0.73 | 0.11 | 0.90 | 28% | 0.98 |
| emotion | logprob | 0.70 | 0.18 | 0.976 | 36% | 0.87 |
| emotion | verbalized | 0.69 | 0.11 | always escalate | 0% | – |
| sms_spam | logprob | 0.63 | 0.09 | 0.762 | 47% | **0.72** |
| sms_spam | verbalized | 0.68 | 0.10 | 0.95 | 6% | 1.00 |

* **Log-prob confidence is over-confident**, especially on AG News and
  Emotion (stated ~0.95, actual ~0.75). Verbalized confidence has a smaller
  calibration error (ECE), but it is coarse. Of 1,200 answers, 887 say
  `CONFIDENCE: 80`, and almost all the rest say 90, 100 or 0. So there are
  only a few possible thresholds. For IMDB and
  Emotion, no verbalized threshold reached 90% on dev, so every row is
  escalated.
* On SMS Spam the logprob threshold did **not** carry over from dev to
  test: kept accuracy dropped from 0.90 to 0.72. That costs F1 in the full
  cascade (see below).

![Threshold sweep](../experiments/results/figures/threshold_sweep.png)

The sweep (REPLAYED, `small → large`, one threshold for all datasets) shows
the trade-off directly. Log-probs give a smooth curve, so you can choose any
point. Verbalized confidence jumps from escalating 7% to escalating 81% with
nothing in between. At the same share escalated, log-probs are as good as or
better than verbalized everywhere except at very low escalation.

## 3. Ablations: which tiers are worth it? (REPLAYED, 800 test rows)

![Cost vs F1](../experiments/results/figures/cost_vs_f1.png)

| plan | confidence | F1 | accuracy | Tier 1 / 2 / 3 decided | LLM calls | est. cost vs large | model time vs large |
|---|---|---:|---:|---|---:|---:|---:|
| large | – | 0.779 | 0.846 | 0 / 0 / 800 | 800 | 1.00 | 1.00 |
| small | logprob | 0.579 | 0.709 | 0 / 800 / 0 | 800 | 0.33 | 0.17 |
| small | verbalized | 0.603 | 0.715 | 0 / 800 / 0 | 800 | 0.41 | 0.24 |
| small_large | logprob | 0.753 | 0.825 | 0 / 313 / 487 | 1287 | 1.04 | 0.83 |
| small_large | verbalized | 0.778 | 0.846 | 0 / 68 / 732 | 1532 | 1.35 | 1.17 |
| tier1_large | – | 0.775 | 0.845 | 365 / 0 / 435 | 435 | 0.64 | 0.60 |
| tier1_small | logprob | 0.645 | 0.759 | 365 / 435 / 0 | 435 | 0.21 | 0.11 |
| tier1_small | verbalized | 0.665 | 0.770 | 365 / 435 / 0 | 435 | 0.25 | 0.14 |
| **full** | logprob | 0.765 | 0.836 | 365 / 114 / 321 | 756 | 0.74 | 0.58 |
| **full** | verbalized | 0.773 | 0.844 | 365 / 16 / 419 | 854 | 0.87 | 0.73 |

![Tier mix](../experiments/results/figures/tier_mix.png)

What we take from this:

1. **The cascade works, but Tier 1 does most of the work.** Tier 1 decides
   46% of rows with no LLM call and loses only 0.004 F1 (`tier1_large`).
2. **The small model barely pays for itself.** Adding it between Tier 1
   and the large model (`full` vs `tier1_large`) lowers F1 by 0.010 and
   *raises* the estimated cost (0.74 vs 0.64), because the small model is
   called on all 435 rows Tier 1 passes on, and 74% of them then go to the
   large model anyway. It does lower *model time* slightly (0.58 vs 0.60),
   because a small-model call is about 4-8× faster than a large one.
3. **Without Tier 1, the small model makes things worse.** `small → large`
   costs more than large-only and has lower F1.
4. **The small model alone is not good enough** for these predicates
   (F1 0.58-0.60 vs 0.78).
5. Per dataset, the saving depends heavily on how well Tier 1 works. With
   the full cascade (logprob), AG News costs 0.27× large-only with F1 0.875
   (vs 0.893). IMDB costs 1.01× (long reviews make every small-model call
   expensive and Tier 1 decides only 22%) with F1 0.85 (vs 0.87).

## 4. LIVE: the real SQL function (80-row slice)

We evaluated query execution on two laptops. The original results are
retained below, followed by the December 7 experiments on the MacBook.

### 4.1 Original 8 GB laptop

LIVE: real `SELECT ... sem_filter(...)` queries on the first 20 test rows
of each dataset (80 rows). Wall-clock time includes PostgreSQL, PL/Python,
HTTP and model loading. Logprob confidence. Files:
[`machines/laptop_8gb_cpu/live_runs.csv`](../experiments/results/machines/laptop_8gb_cpu/live_runs.csv).

| config | what | wall time | per row | small / large calls | Tier 1 / 2 / 3 decided | F1 | accuracy | est. cost vs large_row |
|---|---|---:|---:|---|---|---:|---:|---:|
| `large_row` | large model on every row | 1,452 s | 18.1 s | 0 / 80 | 0 / 0 / 80 | 0.750 | 0.800 | 1.00 |
| `full_row` | full cascade, cold cache | **1,913 s** | 23.9 s | 48 / 34 | 32 / 14 / 34 | 0.754 | 0.812 | 0.68 |
| `full_row_warm` | same query again, warm cache | **1.6 s** | 0.02 s | 0 / 0 | 32 / 14 / 34 | 0.754 | 0.812 | 0.00 |
| `full_batch8` | `sem_filter_batch`, full cascade, 8 per prompt | 1,077 s | 13.5 s | 7 / 5 prompts | 32 / 27 / 21 | 0.657 | 0.713 | 0.41 |

**The cascade was slower than large-only on this laptop.** This is the
most important negative result. The live cascade made 58% fewer
large-model calls and its estimated token cost was 0.68× large-only, with
the same F1. But it took **32% longer** in wall-clock time. In the row-by-row
query the two models take turns (small, large, small, ...), and together
they need more than our 8 GB of RAM, so Ollama keeps swapping them:

| | alone (collection runs) | inside the live cascade |
|---|---:|---:|
| small-model call | ~4-6 s | 13.8 s average |
| large-model call | 18 s (`large_row`) | 36.8 s average, up to 180 s |

The replayed "model time vs large-only" of 0.58 assumes each call runs at
full speed, which is not true here. On a machine that can keep both models
loaded (more RAM, or a GPU), we would expect the live numbers to approach
the replayed ones, which motivated the second set of live experiments.

**Caching works as intended.** Running the same query again took 1.6 s
instead of 1,913 s, with no model calls, and returned identical answers.

**Batching helps wall time only for the cascade, and it hurts accuracy.**

The original batching measurements are described below.

* Small model only (cache off): batch sizes 1, 4, 8, 16 took 3.6, 3.7,
  3.7, 4.1 s per row. **No speed-up.** On CPU the time is spent reading
  the prompt, and a batched prompt contains the same texts. Fewer calls only
  saves the fixed per-call overhead, which is small here. Accuracy fell from
  0.74 (batch 1) to 0.61, 0.60 and 0.55 as more texts shared one prompt.
* Full cascade with batch size 8: 1,077 s, which is 26% faster than
  large-only and 44% faster than the row-by-row cascade. That is mostly
  because `sem_filter_batch` runs all small-model work before any
  large-model work, so the models are not swapped back and forth. But F1
  dropped to 0.657. The batched small model's answers and confidences differ
  from the single-prompt ones the thresholds were calibrated on, so Tier 2
  kept almost twice as many rows (27 vs 14), and overall accuracy fell
  from 0.81 to 0.71. Batched prompts would need their own calibration.

These original measurements come from one run on 80 rows. Execution
time can vary between runs.

### 4.2 MacBook (M1 Pro, 16 GB RAM), December 7, 2026

We ran the live experiments again on a machine with more memory to
determine whether the full cascade could reduce query execution time and
inference costs while maintaining classification accuracy. We evaluated
80 test rows across the four datasets. The results are stored in
[`machines/macbook_m1pro_16gb/live_runs.csv`](../experiments/results/machines/macbook_m1pro_16gb/live_runs.csv)
(also the current top-level `live_runs.csv`).

| configuration | query execution time (s) | small / large LLM calls | F1 | accuracy | estimated cost (USD) |
|---|---:|---|---:|---:|---:|
| large only | 114.68 | 0 / 80 | 0.762 | 81.25% | 0.002126 |
| full cascade (cold cache) | 43.51 | 48 / 35 | 0.754 | 81.25% | 0.001465 |
| full cascade (warm cache) | 0.27 | 0 / 0 | 0.754 | 81.25% | 0 |
| full cascade (batch size 8) | 34.84 | 7 / 5 | 0.657 | 71.25% | 0.000870 |

Compared to directly calling the large LLM, the full cascade reduced
query execution time by 62.1% and estimated inference costs by 31.1%.
Both configurations achieved 81.25% classification accuracy, while the
F1 score decreased by approximately 0.008. Precision increased from
0.750 to 0.767 and recall decreased from 0.774 to 0.742.

Tier 1 classified 32 rows, Tier 2 classified 13 rows, and Tier 3
classified the remaining 35 rows. This reduced the number of large LLM
calls by 56.25%. Although the full cascade made 83 LLM calls in total
compared to 80 for the baseline, the lightweight LLM calls were cheaper
under our assumed token prices.

#### Model execution time

We queried the PostgreSQL sf_llm_calls table for the large-only run
(live-large_row-20261207-144304) and full cascade run
(live-full_row-20261207-144459) to analyze the number of calls and
execution time of each model.

| configuration | model | calls | average seconds | total seconds |
|---|---|---:|---:|---:|
| large only | llama3:latest | 80 | 1.43 | 114.2 |
| full cascade | all-minilm | 4 | 0.25 | 1.0 |
| full cascade | llama3.2:3b | 48 | 0.38 | 18.4 |
| full cascade | llama3:latest | 35 | 0.68 | 23.7 |

The cumulative model-call time decreased from 114.2 s to 43.1 s
(approximately 62.3%). This measurement is separate from the wall-clock
query execution time. The four embedding calls reflect model requests,
not the number of rows evaluated by Tier 1; text embeddings were already
stored in PostgreSQL.

#### Caching and batching

By storing previously computed classifications, the answer cache reduced
execution time from 43.51 s to 0.27 s when we ran the same query again.
There were no additional model calls and the classification metrics
remained unchanged.

| small LLM batch size | query execution time (s) | accuracy |
|---|---:|---:|
| 1 | 93.21 | 75.00% |
| 4 | 25.21 | 66.25% |
| 8 | 24.81 | 60.00% |
| 16 | 25.93 | 55.00% |

Batching helped reduce execution time on the MacBook, but
classification accuracy decreased as batch size increased. The full
batched cascade reduced execution time by approximately 20% compared
to the row-by-row cascade, but F1 decreased from 0.754 to 0.657.
This suggests that confidence thresholds calibrated on individual
texts may not transfer well to prompts containing several text values.

#### Comparison across machines

| machine | large only (s) | full cascade (s) | change in query execution time |
|---|---:|---:|---:|
| original 8 GB CPU laptop | 1452 | 1913 | 32% longer |
| MacBook (M1 Pro, 16 GB RAM) | 114.68 | 43.51 | 62.1% shorter |

The results suggest that the hardware environment affects the efficiency
of semantic filtering in PostgreSQL. We suspect that model loading and
unloading contributed to the increased execution time on the original
machine. The MacBook achieved substantial execution time savings
with comparable classification performance. However, we did not record
its Ollama settings, whether Ollama used the M1 Pro's GPU (it normally
does on Apple Silicon), or whether both models stayed loaded, so we cannot
conclude that RAM alone caused the difference.
Each live configuration was measured once on an 80-row sample.

## 5. Query planner and `COST 10000`

LIVE, 40 SMS Spam test rows, small model only, answers already cached (so
the counts are exact and the run is quick). "Calls" counts how many times
PostgreSQL invoked `sem_filter`, read from `sf_decisions`. Plans are in
`experiments/results/planner_explain.txt`.

| experiment | query | `sem_filter` calls | rows returned |
|---|---|---:|---:|
| order | `WHERE sem_filter(...) AND length(text) < 80`, `COST 10000` | **19** | 3 |
| order | same query, function changed to `COST 1` | 40 | 3 |
| limit | no `LIMIT` | 40 | 21 |
| limit | `LIMIT 3` | **7** | 3 |
| join | plain join with a 3-row table | 40 | 1 |
| join | join first in a `MATERIALIZED` CTE | **3** | 1 |

* **COST changes the order inside one WHERE clause.** With `COST 10000`,
  PostgreSQL checks the cheap `length()` condition first and calls
  `sem_filter` only on the 19 short rows. With `COST 1` it calls
  `sem_filter` first on all 40. Same answer, about half the LLM work.
* **LIMIT stops early.** The executor stops pulling rows once it has 3
  results, so `sem_filter` ran 7 times instead of 40.
* **COST does *not* move `sem_filter` after a join.** PostgreSQL pushes
  the `sem_filter` condition down to the scan of `sf_items`, below the
  join. It judged all 40 rows even though only 3 could survive the join.
  This is normal for PostgreSQL: it always applies a table's own conditions
  where it scans that table. To make the join happen first we had to
  rewrite the query with a `MATERIALIZED` CTE, which cut the calls from 40
  to 3. A real system would need the planner to treat expensive predicates
  specially (as in the "predicate migration" line of work); stock
  PostgreSQL does not.

## 6. LOTUS baseline

`experiments/lotus_baseline.py` (see the README for how to run it) runs
LOTUS 1.2.4's `sem_filter` cascade on the same 800 test rows, predicates
and Ollama models: `llama3.2:3b` as LOTUS's helper (proxy) model and
`llama3:latest` as its oracle. LOTUS learns its thresholds by asking the
large model about a 10% sample of each dataset. LIVE, MacBook, December 9,
2026. Files: `experiments/results/lotus_baseline.csv` and
`experiments/logs/lotus_baseline.jsonl`.

### 6.1 Helper-model proxy (main result)

| dataset | F1 | accuracy | precision | recall | resolved by helper / large | threshold sample rows | learned pos. threshold | time |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| imdb | 0.894 | 0.900 | 0.955 | 0.840 | 60 / 140 | 20 | 0.70 | 545 s |
| ag_news | 0.943 | 0.965 | 0.921 | 0.967 | 20 / 180 | 20 | 0.90 | 155 s |
| emotion | 0.513 | 0.725 | 0.674 | 0.414 | 16 / 184 | 20 | 0.92 | 271 s |
| sms_spam | 0.607 | 0.625 | 0.443 | 0.967 | 28 / 172 | 20 | 0.86 | 227 s |
| **all 800** | **0.745** | **0.804** | 0.705 | 0.790 | 124 / 676 | 80 | – | 1,197 s |

### 6.2 Compared with our cascade (REPLAYED, logprob confidence)

| dataset | our large only | our full cascade | LOTUS cascade | LOTUS: rows sent to large | our full cascade: rows sent to large |
|---|---:|---:|---:|---:|---:|
| imdb | 0.872 | 0.850 | **0.894** | 140 / 200 | 144 / 200 |
| ag_news | 0.893 | 0.875 | **0.943** | 180 / 200 | 35 / 200 |
| emotion | 0.474 | 0.492 | **0.513** | 184 / 200 | 98 / 200 |
| sms_spam | **0.806** | 0.787 | 0.607 | 172 / 200 | 44 / 200 |
| **all 800** | **0.779** | 0.765 | 0.745 | 676 / 800 (+80 sample) | 321 / 800 |

* **Our full cascade has higher overall F1 (0.765 vs 0.745) and accuracy
  (0.836 vs 0.804) while sending 40% of rows to the large model instead of
  85%.** Counting LOTUS's 80 threshold-sample calls, LOTUS made 756
  large-model calls for 800 rows against our 321, and it also ran the
  helper model on every row (we run the small model only on the 435 rows
  Tier 1 cannot decide).
* LOTUS beats our cascade (and even our large-only baseline) on imdb,
  ag_news and emotion. LOTUS formats the prompt its own way (the predicate
  becomes an instruction such as "The news article {text} is about
  sports."), so its large model gives different answers from ours; this
  difference is about prompts, not about the cascade.
* On sms_spam LOTUS is much worse (F1 0.607): it labelled 73 of 140
  legitimate messages as spam. Our large model with our prompt made 20
  such mistakes.
* LOTUS's learned thresholds keep few rows at the helper (8-30% per
  dataset), so it saves little large-model work on these datasets, which
  matches its wall time: 1.5 s per row on the MacBook vs 1.43 s per row for
  our live large-only run and 0.54 s per row for our live full cascade
  (section 4.2; that was an 80-row slice, so this is only a rough
  comparison).
* Our numbers are REPLAYED from answers collected on the 8 GB laptop;
  LOTUS's are from a live run on the MacBook. Rows, predicates and models
  are the same.

### 6.3 Embedding proxy

LOTUS's embedding proxy (`all-minilm`) ran only on imdb: F1 0.882,
accuracy 0.89, but its learned threshold (1.0) sent all 200 rows to the
large model, so the proxy did no work (283 s). ag_news, emotion and
sms_spam were skipped because some similarity scores are negative and
LOTUS 1.2.4 takes their square root (NaN). The script also works around a
LOTUS bug that pairs embedding scores with the wrong rows (see the README).

### 6.4 Smoke tests on the 8 GB laptop

Before the full run, two small smoke tests ran on the 8 GB laptop (files
in `experiments/results/machines/laptop_8gb_cpu/`): the helper proxy on
20 sms_spam rows (F1 0.667, 1,010 s; the same 20 rows took 27 s on the
MacBook) and the embedding proxy on 10 imdb rows (F1 1.0, 817 s).

## Limitations

* **Small samples.** 100 dev and 200 test rows per dataset. Thresholds fit
  on 100 rows are noisy; differences of 0.01-0.02 F1 between plans are
  within noise.
* **Hardware differences.** The 8 GB laptop was CPU-only. The MacBook
  (M1 Pro, 16 GB) differs in CPU, memory and possibly GPU use by Ollama,
  which we did not record. We cannot isolate the effect of RAM, and live
  timings are based on single runs.
* **Estimated inference costs.** The cost column uses assumed per-token prices. The
  model-time column is measured, but only on our hardware.
* **Replay ignores overhead.** Replayed "model time" is just the time
  Ollama reported for generation. The live runs include database, HTTP and
  model-loading time.
* **The baseline is not perfect.** The large model gets F1 0.47 on
  Emotion. It misses many "joy" texts and calls some non-joy texts joyful.
  The cascade copies the large model's mistakes, so on that dataset no
  plan can do much better.
* **Contrast predicates.** Two of the four negated predicates are
  contrasts, not negations (section 1).
* **Fixed prompts.** We tried one prompt per method and did not tune them.
  Batched prompts are a different prompt and can give different answers
  from single prompts (section 4).
* **LOTUS comparison.** LOTUS uses its own prompts, and its numbers are
  live (MacBook) while ours are replayed (8 GB laptop answers).
* **Not tested:** concurrent sessions calling `sem_filter` at the same
  time, very large tables, other embedding models, and controlled GPU inference comparisons.
