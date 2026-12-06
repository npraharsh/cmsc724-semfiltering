"""LIVE experiments: real sem_filter / sem_filter_batch calls through SQL.

Every number this script writes is labeled source=live. Unlike replay.py,
these runs really call Ollama from inside PostgreSQL, so wall-clock times
include the database, PL/Python, HTTP and model loading.

They run on a small SLICE of the test split (default: the first 20 test rows
of each dataset = 80 rows), because CPU-only large-model calls are slow.

Experiments:
    end_to_end   row-by-row sem_filter with plans large / full, cold cache
    cache        the same "full" query again with the cache warm
    batching     sem_filter_batch with batch_size 1, 4, 8, 16 (small model,
                 cache off) and the full cascade with batch_size 8

Before each configuration both LLMs are unloaded from memory so every
configuration starts the same way (and pays its own model-loading time).

RESUMABLE: each finished configuration is appended to
experiments/logs/live_runs.jsonl and skipped on the next run (use --force to
redo). experiments/results/live_runs.csv is rebuilt from that file.

Usage:
    python experiments/live.py                 # everything
    python experiments/live.py --only batching
    python experiments/live.py --per-dataset 5 # quick
    python experiments/live.py --redo full_row,full_row_warm   # run these again
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.common import DATASET_NAMES, DSN, RESULTS_DIR, write_csv  # noqa: E402
from semfilter.metrics import classification_report  # noqa: E402
from semfilter.ollama_client import OllamaClient, OllamaError  # noqa: E402
from semfilter.settings import load_settings  # noqa: E402

LIVE_LOG = ROOT / "experiments" / "logs" / "live_runs.jsonl"


def configurations(per_dataset, stamp):
    """(experiment, name, settings dict, mode) in the order they run.

    `stamp` is added to every cold-cache namespace, so a cold run never
    reuses answers left behind by an earlier (perhaps interrupted) run.
    """
    tag = "n" + str(per_dataset) + "-" + stamp
    configs = []
    # end_to_end: a fresh cache namespace per configuration = cold cache.
    configs.append(("end_to_end", "large_row", {"tiers": "large", "cache_namespace": "e2e-large-" + tag}, "row"))
    configs.append(("end_to_end", "full_row", {"tiers": "full", "cache_namespace": "e2e-full-" + tag}, "row"))
    # cache: rerun the full query in the SAME namespace as full_row = warm
    # cache. main() swaps in full_row's logged namespace if full_row ran in
    # an earlier invocation.
    configs.append(("cache", "full_row_warm", {"tiers": "full", "cache_namespace": "e2e-full-" + tag}, "row"))
    # batching: small model only, cache off, different batch sizes.
    for size in (1, 4, 8, 16):
        configs.append(("batching", "small_batch" + str(size),
                        {"tiers": "small", "use_cache": "off", "batch_size": str(size)}, "batch"))
    # One prompt with 8 IMDB reviews takes the 8B model several minutes on
    # CPU, so this configuration gets a longer HTTP timeout.
    configs.append(("batching", "full_batch8",
                    {"tiers": "full", "batch_size": "8", "timeout": "1800",
                     "cache_namespace": "batch-full-" + tag}, "batch"))
    return configs


def other_sem_filter_queries(conn):
    """Queries from other sessions that are still running sem_filter.

    If a client is killed, PostgreSQL keeps running its query. Such a query
    holds locks on the cache tables and competes for the models, so the
    timings of a new run would be wrong.
    """
    return conn.execute(
        """
        SELECT pid, now() - query_start
        FROM pg_stat_activity
        WHERE state = 'active' AND pid <> pg_backend_pid() AND query ILIKE '%sem_filter%'
        """
    ).fetchall()


def slice_ids(conn, per_dataset):
    rows = conn.execute(
        """
        SELECT id FROM (
            SELECT id, row_number() OVER (PARTITION BY dataset ORDER BY id) AS position
            FROM sf_items WHERE split = 'test'
        ) numbered
        WHERE position <= %s
        ORDER BY id
        """,
        (per_dataset,),
    ).fetchall()
    return [row[0] for row in rows]


def run_row_by_row(conn, ids):
    return conn.execute(
        """
        SELECT i.id, i.dataset, i.label, sem_filter(i.text, d.predicate, i.embedding) AS answer
        FROM sf_items i JOIN sf_datasets d ON d.dataset = i.dataset
        WHERE i.id = ANY(%s)
        ORDER BY i.id
        """,
        (ids,),
    ).fetchall()


def run_batched(conn, ids):
    """One sem_filter_batch call per dataset (each has its own predicate)."""
    groups = conn.execute(
        """
        SELECT d.dataset,
               array_agg(i.id ORDER BY i.id),
               array_agg(i.label ORDER BY i.id),
               sem_filter_batch(array_agg(i.text ORDER BY i.id), d.predicate,
                                array_agg(i.embedding::text ORDER BY i.id))
        FROM sf_items i JOIN sf_datasets d ON d.dataset = i.dataset
        WHERE i.id = ANY(%s)
        GROUP BY d.dataset, d.predicate
        """,
        (ids,),
    ).fetchall()
    rows = []
    for dataset, item_ids, labels, answers in groups:
        for item_id, label, answer in zip(item_ids, labels, answers):
            rows.append((item_id, dataset, label, answer))
    return rows


def run_configuration(experiment, name, overrides, mode, ids, settings):
    import psycopg

    client = OllamaClient(settings["ollama_url"], settings["timeout"])
    for model in (settings["small_model"], settings["large_model"]):
        try:
            client.unload(model)
        except OllamaError:
            pass

    run_id = "live-" + name + "-" + time.strftime("%Y%m%d-%H%M%S")
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute("SET semfilter.run_id = '" + run_id + "'")
        for key, value in overrides.items():
            conn.execute("SELECT set_config(%s, %s, false)", ("semfilter." + key, value))

        start = time.perf_counter()
        if mode == "row":
            rows = run_row_by_row(conn, ids)
        else:
            rows = run_batched(conn, ids)
        wall_seconds = time.perf_counter() - start

        calls = conn.execute(
            """
            SELECT tier, count(*), coalesce(sum(seconds), 0), coalesce(sum(est_cost_usd), 0)
            FROM sf_llm_calls WHERE run_id = %s GROUP BY tier
            """,
            (run_id,),
        ).fetchall()
        tiers = conn.execute(
            """
            SELECT tier, count(*),
                   count(*) FILTER (WHERE small_cached OR large_cached)
            FROM sf_decisions WHERE run_id = %s GROUP BY tier
            """,
            (run_id,),
        ).fetchall()

    calls_by_tier = {tier: (count, seconds, cost) for tier, count, seconds, cost in calls}
    decided = {tier: count for tier, count, _ in tiers}
    cached = sum(hits for _, _, hits in tiers)

    labels = [row[2] for row in rows]
    answers = [bool(row[3]) for row in rows]
    record = {
        "source": "live",
        "experiment": experiment,
        "config": name,
        "run_id": run_id,
        "mode": mode,
        "rows": len(rows),
        "wall_seconds": wall_seconds,
        "seconds_per_row": wall_seconds / max(len(rows), 1),
        "embed_calls": calls_by_tier.get(1, (0, 0, 0))[0],
        "small_calls": calls_by_tier.get(2, (0, 0, 0))[0],
        "large_calls": calls_by_tier.get(3, (0, 0, 0))[0],
        "llm_seconds": sum(value[1] for value in calls_by_tier.values()),
        "est_cost_usd": sum(value[2] for value in calls_by_tier.values()),
        "decided_tier1": decided.get(1, 0),
        "decided_tier2": decided.get(2, 0),
        "decided_tier3": decided.get(3, 0),
        "decisions_using_cache": cached,
    }
    for key, value in overrides.items():
        record["setting_" + key] = value
    record.update(classification_report(answers, labels))
    return record


def read_log():
    records = []
    if LIVE_LOG.exists():
        for line in LIVE_LOG.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--per-dataset", type=int, default=20)
    parser.add_argument("--only", default=None, help="end_to_end, cache or batching")
    parser.add_argument("--force", action="store_true", help="rerun configurations already logged")
    parser.add_argument("--redo", default="",
                        help="comma-separated configuration names to run again, e.g. full_row,full_row_warm")
    args = parser.parse_args()
    redo = [name.strip() for name in args.redo.split(",") if name.strip()]

    import psycopg

    settings = load_settings()
    with psycopg.connect(DSN, autocommit=True) as conn:
        ids = slice_ids(conn, args.per_dataset)
        leftovers = other_sem_filter_queries(conn)
    if leftovers:
        print("Another session is still running sem_filter:")
        for pid, running in leftovers:
            print("   pid", pid, "running for", running)
        print("Wait for it to finish, or stop it with: SELECT pg_cancel_backend(<pid>);")
        return 1
    print("live slice:", len(ids), "test rows (" + str(args.per_dataset) + " per dataset x",
          len(DATASET_NAMES), "datasets)", flush=True)

    done = {}
    for record in read_log():
        done[(record["config"], record["rows"])] = record

    stamp = time.strftime("%Y%m%d%H%M%S")
    LIVE_LOG.parent.mkdir(parents=True, exist_ok=True)
    for experiment, name, overrides, mode in configurations(args.per_dataset, stamp):
        if args.only and experiment != args.only:
            continue
        if (name, len(ids)) in done and not args.force and name not in redo:
            print("skip (already logged):", name, flush=True)
            continue
        if name == "full_row_warm" and ("full_row", len(ids)) in done:
            # Warm = the namespace full_row filled (the latest logged run).
            overrides = dict(overrides)
            overrides["cache_namespace"] = done[("full_row", len(ids))]["setting_cache_namespace"]
        print("running", experiment, name, overrides, flush=True)
        record = run_configuration(experiment, name, overrides, mode, ids, settings)
        with LIVE_LOG.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
        done[(name, len(ids))] = record
        print("   {:.1f}s wall, {} small + {} large calls, F1 {:.3f}".format(
            record["wall_seconds"], record["small_calls"], record["large_calls"], record["f1"]), flush=True)

    # The log keeps every run (including redone ones); the CSV keeps only
    # the latest run of each configuration and slice size.
    write_csv(RESULTS_DIR / "live_runs.csv", list(done.values()))
    print("wrote", (RESULTS_DIR / "live_runs.csv").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
