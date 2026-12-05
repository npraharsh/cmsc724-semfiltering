"""Calibrate Tier 1 and Tier 2 thresholds on the dev split.

Run after scripts/load_data.py and experiments/collect_answers.py
(the small-model phase is enough):

    python experiments/calibrate.py
    python experiments/calibrate.py --target-precision 0.95 --target-accuracy 0.90

What it does, per dataset/predicate:

1. Negated predicate: asked ONCE from the large model and saved to
   data/negated_predicates.json (committed, so it never changes silently).
2. Tier 1 scores with pgvector, for every row:
       raw         = cos(text, predicate)
       contrastive = cos(text, predicate) - cos(text, negated predicate)
   saved to experiments/results/tier1_scores.csv (used by replay).
3. Tier 1 thresholds for BOTH scores at the target precision. We keep the
   score that decides more dev rows, and report both (dev and test).
4. Tier 2 threshold for each confidence method (logprob, verbalized): the
   lowest small-model confidence whose kept dev rows reach the target
   accuracy. If no threshold reaches it, every row is escalated (stored as
   1.01).
5. Calibration error (ECE) and reliability tables for both methods.
6. Writes the chosen thresholds to the sf_thresholds table.

Outputs in experiments/results/:
    tier1_scores.csv, calibration_tier1.csv, calibration_tier2.csv,
    calibration_reliability.csv
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.common import (  # noqa: E402
    DATASET_NAMES, DSN, NEGATIONS_PATH, RESULTS_DIR, load_answers, load_items, predicates, write_csv,
)
from semfilter import prompts  # noqa: E402
from semfilter.calibration import fit_confidence_threshold, fit_tier1_thresholds, tier1_decide  # noqa: E402
from semfilter.confidence import confidence_of  # noqa: E402
from semfilter.metrics import expected_calibration_error, reliability_table  # noqa: E402
from semfilter.ollama_client import OllamaClient  # noqa: E402
from semfilter.settings import load_settings  # noqa: E402

ALWAYS_ESCALATE = 1.01


def get_negations(client, settings):
    """Load saved negations; ask the large model for any that are missing."""
    saved = {}
    if NEGATIONS_PATH.exists():
        saved = json.loads(NEGATIONS_PATH.read_text(encoding="utf-8"))

    changed = False
    for name, predicate in predicates().items():
        if predicate in saved:
            continue
        print("asking", settings["large_model"], "to negate:", predicate)
        result = client.generate(settings["large_model"], prompts.negation_prompt(predicate), num_predict=40)
        sentence = result["text"].strip().splitlines()[0].strip().strip('"').strip()
        saved[predicate] = sentence
        changed = True
        print("   ->", sentence)

    if changed:
        NEGATIONS_PATH.write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    return saved


def compute_tier1_scores(client, settings, negations):
    """Cosine similarities computed by pgvector for every item."""
    import psycopg

    by_name = predicates()
    rows = []
    with psycopg.connect(DSN) as conn:
        for name in DATASET_NAMES:
            predicate = by_name[name]
            vectors, _ = client.embed(settings["embed_model"], [predicate, negations[predicate]])
            positive = "[" + ",".join(repr(v) for v in vectors[0]) + "]"
            negative = "[" + ",".join(repr(v) for v in vectors[1]) + "]"
            result = conn.execute(
                """
                SELECT source_index, split, label,
                       1 - (embedding <=> %s::vector) AS raw,
                       1 - (embedding <=> %s::vector) AS negated
                FROM sf_items
                WHERE dataset = %s
                ORDER BY id
                """,
                (positive, negative, name),
            ).fetchall()
            for source_index, split, label, raw, negated in result:
                rows.append({
                    "dataset": name,
                    "split": split,
                    "source_index": source_index,
                    "label": label,
                    "raw": raw,
                    "negated": negated,
                    "contrastive": raw - negated,
                })
    return rows


def evaluate_tier1(rows, score_name, fitted):
    """Coverage and precision of fitted thresholds on a set of rows."""
    decided = 0
    correct = 0
    for row in rows:
        answer = tier1_decide(row[score_name], fitted["accept"], fitted["reject"])
        if answer is None:
            continue
        decided += 1
        if answer == row["label"]:
            correct += 1
    coverage = decided / max(len(rows), 1)
    precision = correct / decided if decided else None
    return coverage, precision, decided


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target-precision", type=float, default=0.95, help="Tier 1 target precision")
    parser.add_argument("--target-accuracy", type=float, default=0.90, help="Tier 2 target accuracy")
    parser.add_argument("--min-support", type=int, default=5)
    parser.add_argument("--no-db-write", action="store_true", help="do not update sf_thresholds")
    args = parser.parse_args()

    settings = load_settings()
    client = OllamaClient(settings["ollama_url"], settings["timeout"])
    by_name = predicates()

    negations = get_negations(client, settings)
    scores = compute_tier1_scores(client, settings, negations)
    write_csv(RESULTS_DIR / "tier1_scores.csv", scores)

    items = load_items()
    labels = {(item["dataset"], item["source_index"]): item["label"] for item in items}
    answers = load_answers()

    tier1_report = []
    tier2_report = []
    reliability_report = []
    chosen = {}

    for name in DATASET_NAMES:
        predicate = by_name[name]
        dev = [row for row in scores if row["dataset"] == name and row["split"] == "dev"]
        test = [row for row in scores if row["dataset"] == name and row["split"] == "test"]

        # ---------------- Tier 1 ----------------
        best = None
        for score_name in ("raw", "contrastive"):
            fitted = fit_tier1_thresholds(
                [row[score_name] for row in dev],
                [row["label"] for row in dev],
                args.target_precision,
                args.min_support,
            )
            test_coverage, test_precision, _ = evaluate_tier1(test, score_name, fitted)
            tier1_report.append({
                "dataset": name,
                "score_type": score_name,
                "target_precision": args.target_precision,
                "accept_threshold": fitted["accept"],
                "reject_threshold": fitted["reject"],
                "dev_coverage": fitted["coverage"],
                "dev_accept_rows": fitted["accept_count"],
                "dev_reject_rows": fitted["reject_count"],
                "dev_accept_precision": fitted["accept_precision"],
                "dev_reject_precision": fitted["reject_precision"],
                "test_coverage": test_coverage,
                "test_precision": test_precision,
                "chosen": False,
            })
            if best is None or fitted["coverage"] > best[1]["coverage"]:
                best = (score_name, fitted, len(tier1_report) - 1)

        score_name, fitted, report_index = best
        tier1_on = fitted["coverage"] > 0
        if tier1_on:
            tier1_report[report_index]["chosen"] = True

        # ---------------- Tier 2 ----------------
        small_thresholds = {}
        for method in ("logprob", "verbalized"):
            for split in ("dev", "test"):
                confidences = []
                correct = []
                for row in (dev if split == "dev" else test):
                    record = answers.get((name, row["source_index"], settings["small_model"], method))
                    if record is None:
                        continue
                    p_true = record["p_true"]
                    confidences.append(confidence_of(p_true))
                    correct.append(p_true is not None and (p_true >= 0.5) == labels[(name, row["source_index"])])

                if not confidences:
                    continue

                ece = expected_calibration_error(confidences, correct)
                for bin_row in reliability_table(confidences, correct):
                    bin_row.update({"dataset": name, "method": method, "split": split})
                    reliability_report.append(bin_row)

                entry = {
                    "dataset": name,
                    "method": method,
                    "split": split,
                    "rows": len(confidences),
                    "small_accuracy": sum(correct) / len(correct),
                    "mean_confidence": sum(confidences) / len(confidences),
                    "ece": ece,
                    "target_accuracy": args.target_accuracy,
                }

                if split == "dev":
                    fit = fit_confidence_threshold(confidences, correct, args.target_accuracy, args.min_support)
                    threshold = fit["threshold"] if fit["threshold"] is not None else ALWAYS_ESCALATE
                    small_thresholds[method] = threshold
                    entry.update({
                        "threshold": threshold,
                        "kept_fraction": fit["kept_fraction"],
                        "kept_accuracy": fit["kept_accuracy"],
                    })
                else:
                    threshold = small_thresholds.get(method, ALWAYS_ESCALATE)
                    kept = [ok for c, ok in zip(confidences, correct) if c >= threshold]
                    entry.update({
                        "threshold": threshold,
                        "kept_fraction": len(kept) / len(confidences),
                        "kept_accuracy": (sum(kept) / len(kept)) if kept else None,
                    })
                tier2_report.append(entry)

        chosen[name] = {
            "predicate": predicate,
            "negated_predicate": negations[predicate],
            "score_type": score_name if tier1_on else None,
            "accept": fitted["accept"] if tier1_on else None,
            "reject": fitted["reject"] if tier1_on else None,
            "small_logprob": small_thresholds.get("logprob"),
            "small_verbalized": small_thresholds.get("verbalized"),
        }

    write_csv(RESULTS_DIR / "calibration_tier1.csv", tier1_report)
    write_csv(RESULTS_DIR / "calibration_tier2.csv", tier2_report)
    write_csv(RESULTS_DIR / "calibration_reliability.csv", reliability_report)
    (RESULTS_DIR / "thresholds.json").write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")

    # ---------------- print a summary ----------------
    print("\nTier 1 (target precision {:.2f})".format(args.target_precision))
    print("dataset    score        dev_cov  test_cov  test_prec  chosen")
    for row in tier1_report:
        print("{:<10} {:<12} {:>7.2f} {:>9.2f} {:>10} {:>7}".format(
            row["dataset"], row["score_type"], row["dev_coverage"], row["test_coverage"],
            "-" if row["test_precision"] is None else "{:.2f}".format(row["test_precision"]),
            "yes" if row["chosen"] else ""))

    print("\nTier 2 (target accuracy {:.2f})".format(args.target_accuracy))
    print("dataset    method      split  acc    ECE    threshold  kept  kept_acc")
    for row in tier2_report:
        print("{:<10} {:<11} {:<5} {:>5.2f} {:>6.3f} {:>10.3f} {:>5.2f} {:>9}".format(
            row["dataset"], row["method"], row["split"], row["small_accuracy"], row["ece"],
            row["threshold"], row["kept_fraction"],
            "-" if row["kept_accuracy"] is None else "{:.2f}".format(row["kept_accuracy"])))

    if not args.no_db_write:
        import psycopg
        with psycopg.connect(DSN) as conn:
            for name, values in chosen.items():
                conn.execute(
                    """
                    INSERT INTO sf_thresholds
                        (predicate, negated_predicate, tier1_score_type, tier1_accept, tier1_reject,
                         small_threshold_logprob, small_threshold_verbalized, notes, calibrated_at)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (predicate) DO UPDATE SET
                        negated_predicate = EXCLUDED.negated_predicate,
                        tier1_score_type = EXCLUDED.tier1_score_type,
                        tier1_accept = EXCLUDED.tier1_accept,
                        tier1_reject = EXCLUDED.tier1_reject,
                        small_threshold_logprob = EXCLUDED.small_threshold_logprob,
                        small_threshold_verbalized = EXCLUDED.small_threshold_verbalized,
                        notes = EXCLUDED.notes,
                        calibrated_at = now()
                    """,
                    (
                        values["predicate"], values["negated_predicate"], values["score_type"],
                        values["accept"], values["reject"], values["small_logprob"],
                        values["small_verbalized"],
                        "dataset={} target_precision={} target_accuracy={}".format(
                            name, args.target_precision, args.target_accuracy),
                    ),
                )
        print("\nwrote thresholds for", len(chosen), "predicates to sf_thresholds")

    return 0


if __name__ == "__main__":
    sys.exit(main())
