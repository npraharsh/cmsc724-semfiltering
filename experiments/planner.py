"""Query-planner experiments: how PostgreSQL schedules an expensive function.

All runs are LIVE SQL (source=live) on a small slice of SMS Spam test rows,
with semfilter.tiers = 'small' and a dedicated cache namespace. The first
query warms the cache, so later queries cost almost no LLM time; what we
measure is how many times PostgreSQL CALLS sem_filter (= rows the LLM
would have to judge on a cold cache) and the plan it picks.

Each experiment runs inside a transaction that is rolled back, so ALTER
FUNCTION ... COST changes never stick and no log rows are left behind.

Experiments:
    order   WHERE sem_filter(...) AND length(text) < 80
            with COST 10000 (ours) vs COST 1. PostgreSQL orders the
            conditions of one WHERE clause by estimated cost, so with a high
            cost the cheap length() test runs first.
    limit   WHERE sem_filter(...) LIMIT 3: execution stops early, so only
            some rows are judged.
    join    the slice joined to a 3-row table of "wanted" ids. PostgreSQL
            pushes sem_filter down to the scan (it only needs one table), so
            it judges every slice row BEFORE the join, whatever the COST.
            Rewriting with a MATERIALIZED CTE forces the join to happen first.

Output: experiments/results/planner_live.csv and planner_explain.txt
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.common import DSN, RESULTS_DIR, write_csv  # noqa: E402

SLICE_SIZE = 40
PREDICATE_SQL = "(SELECT predicate FROM sf_datasets WHERE dataset = 'sms_spam')"


def queries(slice_ids):
    id_list = "ARRAY[" + ",".join(str(i) for i in slice_ids) + "]"
    wanted = ",".join(str(i) for i in slice_ids[:3])
    return [
        ("order", "cost_10000",
         None,
         "SELECT id FROM sf_items WHERE id = ANY(" + id_list + ") "
         "AND sem_filter(text, " + PREDICATE_SQL + ") AND length(text) < 80"),
        ("order", "cost_1",
         "ALTER FUNCTION sem_filter(text, text, vector) COST 1",
         "SELECT id FROM sf_items WHERE id = ANY(" + id_list + ") "
         "AND sem_filter(text, " + PREDICATE_SQL + ") AND length(text) < 80"),
        ("limit", "no_limit",
         None,
         "SELECT id FROM sf_items WHERE id = ANY(" + id_list + ") "
         "AND sem_filter(text, " + PREDICATE_SQL + ")"),
        ("limit", "limit_3",
         None,
         "SELECT id FROM sf_items WHERE id = ANY(" + id_list + ") "
         "AND sem_filter(text, " + PREDICATE_SQL + ") LIMIT 3"),
        ("join", "plain_join",
         "CREATE TEMP TABLE wanted AS SELECT unnest(ARRAY[" + wanted + "]) AS id",
         "SELECT i.id FROM sf_items i JOIN wanted w ON w.id = i.id "
         "WHERE i.id = ANY(" + id_list + ") AND sem_filter(i.text, " + PREDICATE_SQL + ")"),
        ("join", "join_first_cte",
         "CREATE TEMP TABLE wanted AS SELECT unnest(ARRAY[" + wanted + "]) AS id",
         "WITH joined AS MATERIALIZED ("
         "  SELECT i.id, i.text FROM sf_items i JOIN wanted w ON w.id = i.id "
         "  WHERE i.id = ANY(" + id_list + ")) "
         "SELECT id FROM joined WHERE sem_filter(text, " + PREDICATE_SQL + ")"),
    ]


def run_one(conn, experiment, name, setup, sql):
    import psycopg

    run_id = "planner-" + name + "-" + time.strftime("%H%M%S")
    with conn.transaction() as transaction:
        conn.execute("SET LOCAL semfilter.run_id = '" + run_id + "'")
        conn.execute("SET LOCAL semfilter.tiers = 'small'")
        conn.execute("SET LOCAL semfilter.cache_namespace = 'planner'")
        if setup:
            conn.execute(setup)

        plan_lines = [row[0] for row in conn.execute("EXPLAIN (ANALYZE, VERBOSE, COSTS) " + sql).fetchall()]
        invocations = conn.execute("SELECT count(*) FROM sf_decisions WHERE run_id = %s", (run_id,)).fetchone()[0]
        calls = conn.execute("SELECT count(*) FROM sf_llm_calls WHERE run_id = %s AND tier > 1",
                             (run_id,)).fetchone()[0]
        returned = len(conn.execute(sql).fetchall())  # second execution, cache is warm now
        execution_ms = None
        for line in plan_lines:
            if line.startswith("Execution Time"):
                execution_ms = float(line.split(":")[1].strip().split()[0])
        # Undo everything done in this block (SET LOCAL, the temp table, the
        # ALTER FUNCTION ... COST 1 and the log rows). In psycopg 3 this is
        # done by raising Rollback; the `with` block catches it.
        raise psycopg.Rollback(transaction)

    record = {
        "source": "live",
        "experiment": experiment,
        "config": name,
        "sem_filter_invocations": invocations,
        "llm_calls_in_explain_run": calls,
        "rows_returned": returned,
        "explain_execution_ms": execution_ms,
    }
    return record, plan_lines


def main():
    import psycopg

    with psycopg.connect(DSN) as conn:
        slice_ids = [row[0] for row in conn.execute(
            "SELECT id FROM sf_items WHERE dataset = 'sms_spam' AND split = 'test' ORDER BY id LIMIT %s",
            (SLICE_SIZE,),
        ).fetchall()]

        # Warm the 'planner' cache namespace once (this part is committed, so
        # later runs are fast).
        print("warming cache for", len(slice_ids), "rows (small model)...", flush=True)
        conn.execute("SET semfilter.tiers = 'small'")
        conn.execute("SET semfilter.cache_namespace = 'planner'")
        conn.execute("SET semfilter.run_id = 'planner-warmup'")
        conn.execute("SELECT count(*) FROM sf_items WHERE id = ANY(%s) AND sem_filter(text, "
                     + PREDICATE_SQL + ")", (slice_ids,))
        conn.commit()
        conn.execute("RESET ALL")

        records = []
        explain_text = []
        for experiment, name, setup, sql in queries(slice_ids):
            record, plan_lines = run_one(conn, experiment, name, setup, sql)
            records.append(record)
            explain_text.append("=== " + experiment + " / " + name + " ===")
            explain_text.append(sql)
            explain_text.extend(plan_lines)
            explain_text.append("")
            print("{:<6} {:<15} sem_filter called {:>3} times, returned {} rows".format(
                experiment, name, record["sem_filter_invocations"], record["rows_returned"]), flush=True)

        cost = conn.execute(
            "SELECT procost FROM pg_proc WHERE proname = 'sem_filter'").fetchone()[0]
        print("sem_filter COST after the experiments (should be 10000):", cost)

    write_csv(RESULTS_DIR / "planner_live.csv", records)
    (RESULTS_DIR / "planner_explain.txt").write_text("\n".join(explain_text) + "\n", encoding="utf-8")
    print("wrote planner_live.csv and planner_explain.txt")
    return 0


if __name__ == "__main__":
    sys.exit(main())
