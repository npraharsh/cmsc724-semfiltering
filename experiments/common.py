"""Helpers shared by the experiment scripts."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
LOG_PATH = ROOT / "experiments" / "logs" / "answers.jsonl"
NEGATIONS_PATH = DATA_DIR / "negated_predicates.json"
RESULTS_DIR = ROOT / "experiments" / "results"
DSN = "host=localhost port=5433 dbname=semantic_filter user=postgres password=postgres"

DATASET_NAMES = ["imdb", "ag_news", "emotion", "sms_spam"]


def predicates():
    """Dataset name -> predicate text (defined in scripts/load_data.py)."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from load_data import DATASETS
    return {name: spec["predicate"] for name, spec in DATASETS.items()}


def load_items():
    """All evaluation rows from data/*.csv, with their predicate attached."""
    by_name = predicates()
    items = []
    for name in DATASET_NAMES:
        path = DATA_DIR / (name + ".csv")
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                items.append({
                    "dataset": name,
                    "split": row["split"],
                    "source_index": int(row["source_index"]),
                    "label": row["label"] == "true",
                    "text": row["text"],
                    "predicate": by_name[name],
                })
    return items


def load_answers(path=LOG_PATH):
    """Logged answers keyed by (dataset, source_index, model, method)."""
    answers = {}
    if not path.exists():
        return answers
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (record["dataset"], record["source_index"], record["model"], record["method"])
            answers[key] = record
    return answers


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = []
        for row in rows:
            for key in row:
                if key not in fieldnames:
                    fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _format(row.get(key)) for key in fieldnames})
    return path


def _format(value):
    if isinstance(value, float):
        return round(value, 6)
    return value
