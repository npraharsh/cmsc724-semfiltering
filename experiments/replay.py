"""Ablations and confidence-method comparison by REPLAYING logged answers.

Every number this script writes is labeled source=replayed. It does not
call any model: it feeds the answers logged by collect_answers.py through
semfilter.cascade.decide_many (the same routing code sem_filter uses in
SQL) and adds up the logged tokens and seconds of the calls each
configuration WOULD have made.

What "replayed seconds" means: the sum of logged per-call LLM latencies
for the calls a configuration needs. It ignores database and Python
overhead, and every call was measured with only one model loaded. Live,
end-to-end SQL timings come from experiments/live.py instead.

Rows evaluated: test rows that have BOTH small-model answers and a
large-model answer (so every configuration is scored on the same rows).

Outputs (experiments/results/):
    ablation_replayed.csv       one row per (plan, method, dataset) + ALL
    threshold_sweep_replayed.csv  small->large with every Tier 2 threshold
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.common import (  # noqa: E402
    DATASET_NAMES, RESULTS_DIR, load_answers, load_items, write_csv,
)
from semfilter import cascade  # noqa: E402
from semfilter.classifier import Judgment  # noqa: E402
from semfilter.metrics import classification_report, estimated_cost  # noqa: E402
from semfilter.settings import load_settings  # noqa: E402

PLANS_IN_ORDER = ["large", "small", "small_large", "tier1_large", "tier1_small", "full"]
METHODS = ["logprob", "verbalized"]


def read_tier1_scores():
    import csv
    scores = {}
    with (RESULTS_DIR / "tier1_scores.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = (row["dataset"], int(row["source_index"]))
            scores[key] = {
                "raw": float(row["raw"]),
                "contrastive": float(row["contrastive"]),
            }
    return scores


def read_thresholds():
    data = json.loads((RESULTS_DIR / "thresholds.json").read_text(encoding="utf-8"))
    result = {}
    for name, values in data.items():
        small = {}
        if values.get("small_logprob") is not None:
            small["logprob"] = values["small_logprob"]
        if values.get("small_verbalized") is not None:
            small["verbalized"] = values["small_verbalized"]
        result[name] = cascade.Thresholds(
            score_type=values["score_type"],
            accept=values["accept"],
            reject=values["reject"],
            negated_predicate=values["negated_predicate"],
            small_threshold=small,
        )
    return result


def judgment_from_log(record):
    return Judgment(
        model=record["model"],
        method=record["method"],
        p_true=record["p_true"],
        prompt_tokens=record["prompt_tokens"],
        output_tokens=record["output_tokens"],
        seconds=record["seconds"],
    )


def evaluation_rows(items, answers, settings):
    """Test rows that have every answer a configuration might need."""
    rows = []
    for item in items:
        if item["split"] != "test":
            continue
        needed = [
            (settings["small_model"], "logprob"),
            (settings["small_model"], "verbalized"),
            (settings["large_model"], "logprob"),
        ]
        complete = True
        for model, method in needed:
            if (item["dataset"], item["source_index"], model, method) not in answers:
                complete = False
        if complete:
            rows.append(item)
    return rows


def run_configuration(rows, plan, method, thresholds, tier1, answers, settings, small_threshold_override=None):
    """Replay one configuration over `rows` of ONE dataset."""
    name = rows[0]["dataset"]
    limits = thresholds[name]
    if small_threshold_override is not None:
        limits = cascade.Thresholds(
            score_type=limits.score_type, accept=limits.accept, reject=limits.reject,
            negated_predicate=limits.negated_predicate,
            small_threshold={method: small_threshold_override},
        )

    scores = []
    for row in rows:
        values = tier1[(row["dataset"], row["source_index"])]
        scores.append(values.get(limits.score_type) if limits.score_type else None)

    def judge_small(indexes):
        return [judgment_from_log(answers[(rows[i]["dataset"], rows[i]["source_index"], settings["small_model"], method)])
                for i in indexes]

    def judge_large(indexes):
        return [judgment_from_log(answers[(rows[i]["dataset"], rows[i]["source_index"], settings["large_model"], "logprob")])
                for i in indexes]

    return cascade.decide_many(plan, scores, limits, method, judge_small, judge_large,
                               settings["default_small_threshold"])


def summarize(decisions, rows, settings):
    labels = [row["label"] for row in rows]
    predictions = [decision.label for decision in decisions]
    report = classification_report(predictions, labels)

    small_calls = 0
    large_calls = 0
    seconds = 0.0
    cost = 0.0
    tiers = {1: 0, 2: 0, 3: 0}
    for decision in decisions:
        tiers[decision.tier] += 1
        for judgment in (decision.small, decision.large):
            if judgment is None:
                continue
            if judgment.model == settings["small_model"]:
                small_calls += 1
            else:
                large_calls += 1
            seconds += judgment.seconds
            cost += estimated_cost(judgment.model, judgment.prompt_tokens, judgment.output_tokens)

    report.update({
        "decided_tier1": tiers[1],
        "decided_tier2": tiers[2],
        "decided_tier3": tiers[3],
        "small_calls": small_calls,
        "large_calls": large_calls,
        "llm_calls": small_calls + large_calls,
        "llm_seconds": seconds,
        "est_cost_usd": cost,
    })
    return report


def main():
    settings = load_settings()
    items = load_items()
    answers = load_answers()
    tier1 = read_tier1_scores()
    thresholds = read_thresholds()

    rows = evaluation_rows(items, answers, settings)
    by_dataset = {name: [r for r in rows if r["dataset"] == name] for name in DATASET_NAMES}
    print("evaluated test rows (with all answers):",
          {name: len(group) for name, group in by_dataset.items()})
    if not rows:
        print("Nothing to replay yet: run experiments/collect_answers.py first.")
        return 1

    output = []
    for plan in PLANS_IN_ORDER:
        plan_methods = METHODS if 2 in cascade.TIER_PLANS[plan] else ["n/a"]
        for method in plan_methods:
            replay_method = "logprob" if method == "n/a" else method
            all_decisions = []
            all_rows = []
            for name in DATASET_NAMES:
                group = by_dataset[name]
                if not group:
                    continue
                decisions = run_configuration(group, plan, replay_method, thresholds, tier1, answers, settings)
                all_decisions.extend(decisions)
                all_rows.extend(group)
                entry = {"source": "replayed", "plan": plan, "method": method, "dataset": name}
                entry.update(summarize(decisions, group, settings))
                output.append(entry)
            entry = {"source": "replayed", "plan": plan, "method": method, "dataset": "ALL"}
            entry.update(summarize(all_decisions, all_rows, settings))
            output.append(entry)

    # Relative cost and time compared with the large-only baseline.
    baseline = {}
    for entry in output:
        if entry["plan"] == "large":
            baseline[entry["dataset"]] = entry
    for entry in output:
        base = baseline[entry["dataset"]]
        entry["cost_vs_large_only"] = entry["est_cost_usd"] / base["est_cost_usd"] if base["est_cost_usd"] else None
        entry["seconds_vs_large_only"] = entry["llm_seconds"] / base["llm_seconds"] if base["llm_seconds"] else None
        entry["f1_minus_large_only"] = entry["f1"] - base["f1"]

    write_csv(RESULTS_DIR / "ablation_replayed.csv", output)

    # Threshold sweep for small->large (no Tier 1), both methods.
    sweep = []
    steps = [0.5 + 0.025 * i for i in range(21)] + [1.01]
    for method in METHODS:
        for threshold in steps:
            all_decisions = []
            all_rows = []
            for name in DATASET_NAMES:
                group = by_dataset[name]
                if not group:
                    continue
                all_decisions.extend(run_configuration(group, "small_large", method, thresholds, tier1,
                                                       answers, settings, small_threshold_override=threshold))
                all_rows.extend(group)
            entry = {"source": "replayed", "plan": "small_large", "method": method,
                     "small_threshold": round(threshold, 3)}
            entry.update(summarize(all_decisions, all_rows, settings))
            entry["escalated_fraction"] = entry["large_calls"] / max(len(all_rows), 1)
            sweep.append(entry)
    write_csv(RESULTS_DIR / "threshold_sweep_replayed.csv", sweep)

    print("\nALL datasets (replayed):")
    print("plan          method      F1     acc    tier1  small  large  cost_vs_large  secs_vs_large")
    for entry in output:
        if entry["dataset"] != "ALL":
            continue
        print("{:<13} {:<10} {:>6.3f} {:>6.3f} {:>6} {:>6} {:>6} {:>13.3f} {:>14.3f}".format(
            entry["plan"], entry["method"], entry["f1"], entry["accuracy"], entry["decided_tier1"],
            entry["small_calls"], entry["large_calls"], entry["cost_vs_large_only"] or 0,
            entry["seconds_vs_large_only"] or 0))
    print("\nwrote", (RESULTS_DIR / "ablation_replayed.csv").relative_to(ROOT), "and",
          (RESULTS_DIR / "threshold_sweep_replayed.csv").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
