"""Ask the models about every evaluation item once and log the answers.

This is the long-running job. Everything else (calibration, ablations,
confidence comparison) is computed by REPLAYING these logged answers through
the same cascade code that runs in SQL, so we do not have to call the LLMs
again for every configuration.

Output: experiments/logs/answers.jsonl, one JSON object per line:
    dataset, split, source_index, model, method, p_true, raw_text,
    prompt_tokens, output_tokens, seconds, logged_at

The job is RESUMABLE: on start it reads the log and skips every
(dataset, source_index, model, method) that is already there. Stopping it
(Ctrl+C, closing the terminal, a reboot) loses at most the call in progress.

Phases run one model at a time, and the other model is unloaded from memory
first, because loading both on an 8 GB laptop causes heavy swapping.

Usage (repo root):
    python experiments/collect_answers.py                    # all phases
    python experiments/collect_answers.py --phases small     # only small model
    python experiments/collect_answers.py --per-dataset 20   # quick subset
"""

import argparse
import datetime
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments.common import LOG_PATH, load_items  # noqa: E402
from semfilter.classifier import classify  # noqa: E402
from semfilter.ollama_client import OllamaClient, OllamaError  # noqa: E402
from semfilter.settings import load_settings  # noqa: E402


def phases_for(settings, wanted):
    """List of (phase name, model, method, splits)."""
    small = settings["small_model"]
    large = settings["large_model"]
    all_phases = [
        # Small model: both confidence methods, dev (calibration) and test.
        ("small", small, "logprob", ["dev", "test"]),
        ("small", small, "verbalized", ["dev", "test"]),
        # Large model: its answer is final, so only the one-word prompt is
        # needed, and only on test (nothing is calibrated on its output).
        ("large", large, "logprob", ["test"]),
    ]
    return [phase for phase in all_phases if phase[0] in wanted]


def read_done_keys(path):
    done = set()
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                # A half-written last line from an interrupted run: ignore.
                continue
            done.add((record["dataset"], record["source_index"], record["model"], record["method"]))
    return done


def select_items(items, splits, per_dataset):
    """Pick items for a phase. Dev rows first, so calibration can start early.

    With --per-dataset N we take the first N rows of each dataset and split
    (the CSV order is already shuffled), so quick runs are a fixed subset.
    """
    chosen = []
    for split in splits:
        counts = {}
        for item in items:
            if item["split"] != split:
                continue
            seen = counts.get(item["dataset"], 0)
            if per_dataset is not None and seen >= per_dataset:
                continue
            counts[item["dataset"]] = seen + 1
            chosen.append(item)
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phases", default="small,large", help="comma list of: small, large")
    parser.add_argument("--per-dataset", type=int, default=None, help="only the first N rows per dataset and split")
    parser.add_argument("--datasets", default=None, help="comma list, default all")
    args = parser.parse_args()

    settings = load_settings()
    # CPU-only large-model calls on long reviews can take minutes, so this
    # long-running job uses a generous timeout.
    client = OllamaClient(settings["ollama_url"], max(settings["timeout"], 900))
    items = load_items()
    if args.datasets:
        keep = set(args.datasets.split(","))
        items = [item for item in items if item["dataset"] in keep]

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    done = read_done_keys(LOG_PATH)
    print("already logged:", len(done), "answers in", LOG_PATH.relative_to(ROOT), flush=True)

    wanted = set(args.phases.split(","))
    models_in_use = [settings["small_model"], settings["large_model"]]

    for phase_name, model, method, splits in phases_for(settings, wanted):
        todo = []
        for item in select_items(items, splits, args.per_dataset):
            key = (item["dataset"], item["source_index"], model, method)
            if key not in done:
                todo.append(item)

        print("\n== phase", phase_name, model, method, "splits=" + ",".join(splits),
              "| to do:", len(todo), flush=True)
        if not todo:
            continue

        for other in models_in_use:
            if other != model:
                try:
                    client.unload(other)
                except OllamaError:
                    pass

        started = time.perf_counter()
        for number, item in enumerate(todo, start=1):
            judgment = None
            for attempt in range(1, 4):
                try:
                    judgment = classify(client, model, item["text"], item["predicate"], method,
                                        settings["max_text_chars"])
                    break
                except OllamaError as error:
                    print("  attempt", attempt, "failed:", error, flush=True)
                    time.sleep(30 * attempt)
            if judgment is None:
                print("  giving up after 3 attempts; rerun the script to resume", flush=True)
                return 1

            record = {
                "dataset": item["dataset"],
                "split": item["split"],
                "source_index": item["source_index"],
                "model": model,
                "method": method,
                "p_true": judgment.p_true,
                "raw_text": judgment.raw_text,
                "prompt_tokens": judgment.prompt_tokens,
                "output_tokens": judgment.output_tokens,
                "seconds": round(judgment.seconds, 4),
                "logged_at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            with LOG_PATH.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")

            if number % 25 == 0 or number == len(todo):
                elapsed = time.perf_counter() - started
                per_item = elapsed / number
                remaining = per_item * (len(todo) - number) / 60
                print("  {}/{}  {:.1f}s per item  ~{:.0f} min left".format(
                    number, len(todo), per_item, remaining), flush=True)

    print("\nall requested phases complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
