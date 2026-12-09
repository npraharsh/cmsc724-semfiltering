# Results per machine

The experiment scripts always write to the same paths
(`experiments/results/*.csv`, `experiments/results/figures/*.png`), so a
rerun on another machine overwrites the previous one. This folder keeps a
frozen copy of each machine's outputs so both runs stay in the repo.

The files directly in `experiments/results/` are whatever ran last
(currently the MacBook run). `experiments/logs/live_runs.jsonl` is an
append-only log and holds both machines' live runs (first 10 lines: 8 GB
laptop, last 8 lines: MacBook).

| folder | machine | date | what was run |
|---|---|---|---|
| [`laptop_8gb_cpu/`](laptop_8gb_cpu/) | Windows 10 laptop, Intel i5-8250U (4 cores), 8 GB RAM, CPU only, Ollama 0.40.21 | live runs Dec 6, 2026; LOTUS smoke tests Dec 9 | answer collection, calibration, live SQL runs, LOTUS smoke tests |
| [`macbook_m1pro_16gb/`](macbook_m1pro_16gb/) | MacBook Pro, Apple M1 Pro, 16 GB RAM | Dec 7, 2026; LOTUS Dec 9 | calibration (`calibrate.py`), live SQL runs (`live.py --force`), full LOTUS baseline |

The model answers used by the REPLAYED results
(`experiments/logs/answers.jsonl`) were collected once, on the 8 GB laptop,
and were not collected again on the MacBook.

## Files

| file | what it is |
|---|---|
| `live_runs.csv` | the LIVE results (`experiments/live.py`): end-to-end, cache and batching runs on the 80-row slice |
| `live_runs.jsonl` | that machine's lines of `experiments/logs/live_runs.jsonl` |
| `batching.png` | the batching figure drawn from that machine's `live_runs.csv` |
| `calibration_tier1.csv`, `calibration_tier2.csv`, `calibration_reliability.csv`, `thresholds.json`, `tier1_scores.csv` | calibration outputs (`experiments/calibrate.py`) |
| `lotus_baseline_smoke.csv`, `lotus_baseline_smoke.jsonl` | 8 GB laptop only: LOTUS smoke tests (sms_spam helper proxy on 20 rows; imdb embedding proxy on 10 rows; the sms_spam embedding proxy was skipped because of negative similarity scores) |
| `lotus_baseline.csv`, `lotus_baseline.jsonl` | MacBook only: the full LOTUS baseline run (same as `experiments/results/lotus_baseline.csv` and `experiments/logs/lotus_baseline.jsonl`) |
| `live_stdout.txt` | 8 GB laptop only: the start of the console output of `live.py` |

The calibration outputs of the two machines differ only in the 5th-6th
decimal of the embedding scores (the embeddings were recomputed). Every
chosen score type, coverage and test precision is the same, and the Tier 2
thresholds are identical, so the calibration tables in
[docs/results.md](../../../docs/results.md) hold for both machines.

The 8 GB LOTUS smoke tests are kept only here, not in
`experiments/logs/lotus_baseline.jsonl`, so they are not mixed with the
full MacBook run in that log.
