"""LOTUS baseline: run LOTUS's sem_filter cascade on our 800 test rows.

    python experiments/lotus_baseline.py                                # helper-LM proxy, all 4 datasets
    python experiments/lotus_baseline.py --proxy embedding              # embedding proxy (all-minilm)
    python experiments/lotus_baseline.py --datasets sms_spam --limit 20 # quick smoke test

Run this in the SEPARATE LOTUS venv (see README, "LOTUS baseline"):
LOTUS needs Python 3.10-3.12 and many extra packages (requirements-lotus.txt).

What it does, per dataset:
  * the same test rows as our project (data/<dataset>.csv, split == "test")
  * the same predicate (from scripts/load_data.py), turned into a LOTUS
    instruction by inserting the {text} column, e.g.
    "The message {text} is spam, such as an advertisement, prize offer, or scam."
  * the same Ollama models: llama3:latest (main), llama3.2:3b (helper),
    all-minilm (embedding proxy)
  * texts are cut to 1500 characters, exactly like our sem_filter does
  * LOTUS's cascade with recall/precision targets 0.9, a 10% sample for
    learning thresholds, failure probability 0.2

LOTUS learns its two thresholds by asking the LARGE model about a 10% sample
of rows, so the large-model calls are the sample rows plus the rows it
resolves. Both are recorded.

Two LOTUS 1.2.4 problems with the embedding proxy are handled here (see
embedding_proxy_frame): its scores are paired with rows in the wrong order,
and negative similarity scores crash its sampler. A dataset that cannot run
correctly is SKIPPED with the reason printed and written to the log.

Output (never touches our other result files):
  experiments/logs/lotus_baseline.jsonl     one raw record per dataset run (appended)
  experiments/results/lotus_baseline.csv    rebuilt from the log: the latest run of each
                                            (proxy, dataset, rows) plus an ALL row
"""

import argparse
import csv
import dataclasses
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from load_data import DATASETS  # noqa: E402  (our predicates; standard library only)
from semfilter.metrics import classification_report  # noqa: E402
from semfilter.prompts import shorten  # noqa: E402

DATA_DIR = ROOT / "data"
LOG_PATH = ROOT / "experiments" / "logs" / "lotus_baseline.jsonl"
CSV_PATH = ROOT / "experiments" / "results" / "lotus_baseline.csv"
INDEX_DIR = ROOT / "experiments" / "logs" / "lotus_index"   # FAISS files, git-ignored

DATASET_ORDER = ["imdb", "ag_news", "emotion", "sms_spam"]
MAX_TEXT_CHARS = 1500   # same cut as semfilter.settings max_text_chars
SEED = 724

# LOTUS calls models through LiteLLM. LiteLLM's own "ollama/" and
# "ollama_chat/" providers refuse the logprobs parameter (UnsupportedParamsError),
# and LOTUS's helper-LM cascade needs token log-probabilities. Ollama's
# OpenAI-compatible endpoint (/v1) does return them, so we reach Ollama as an
# "openai/" model there. The API key is required by the client but ignored.
OLLAMA_OPENAI_URL = "http://localhost:11434/v1"
OLLAMA_API_KEY = "ollama"
MAIN_MODEL = "openai/llama3:latest"
HELPER_MODEL = "openai/llama3.2:3b"
# Embeddings need no log-probs, and LOTUS's LiteLLMRM cannot be given an
# api_base, so this one uses LiteLLM's Ollama provider (localhost:11434).
EMBEDDING_MODEL = "ollama/all-minilm"

# Where the {text} column goes in each predicate. Removing the inserted part
# gives back our exact predicate (checked in make_instruction).
TEXT_INSERTIONS = {
    "imdb": ("The review", " {text}"),
    "ag_news": ("The news article", " {text}"),
    "emotion": ("The writer", " of {text}"),
    "sms_spam": ("The message", " {text}"),
}


class SkipRun(Exception):
    """This configuration cannot run correctly; the message says why."""


def make_instruction(dataset):
    predicate = DATASETS[dataset]["predicate"]
    subject, insertion = TEXT_INSERTIONS[dataset]
    if not predicate.startswith(subject):
        raise ValueError("predicate for " + dataset + " no longer starts with " + repr(subject))
    instruction = subject + insertion + predicate[len(subject):]
    assert instruction.replace(insertion, "", 1) == predicate
    return instruction


def load_test_rows(dataset, limit):
    path = DATA_DIR / (dataset + ".csv")
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["split"] != "test":
                continue
            rows.append({
                "source_index": int(row["source_index"]),
                "text": shorten(row["text"], MAX_TEXT_CHARS),
                "label": row["label"] == "true",
            })
    if limit:
        rows = rows[:limit]
    return rows


def configure_lotus(proxy, parallel):
    import lotus
    from lotus.models import LM

    main_lm = LM(model=MAIN_MODEL, api_base=OLLAMA_OPENAI_URL, api_key=OLLAMA_API_KEY, max_batch_size=parallel)
    helper_lm = LM(model=HELPER_MODEL, api_base=OLLAMA_OPENAI_URL, api_key=OLLAMA_API_KEY,
                   max_batch_size=parallel)
    if proxy == "helper":
        lotus.settings.configure(lm=main_lm, helper_lm=helper_lm)
    else:
        from lotus.models import LiteLLMRM
        from lotus.vector_store import FaissVS

        retriever = LiteLLMRM(model=EMBEDDING_MODEL)
        lotus.settings.configure(lm=main_lm, helper_lm=helper_lm, rm=retriever, vs=FaissVS())
    return main_lm, helper_lm


def check_helper_logprobs(helper_lm):
    """Fail loudly if Ollama does not return the log-probs LOTUS needs.

    Without them LOTUS silently scores every helper answer as exactly 0 or 1,
    so the "cascade" would just trust or distrust the helper blindly.
    """
    messages = [[{"role": "user", "content": "Is the sky blue on a clear day? Answer True or False."}]]
    output = helper_lm(messages, show_progress_bar=False, logprobs=True, top_logprobs=10)
    tokens_seen = []
    for position in output.logprobs[0] or []:
        candidates = [top.token for top in (position.top_logprobs or [])]
        tokens_seen.append(candidates)
        if "True" in candidates and "False" in candidates:
            return
    raise SkipRun(
        "The helper model's response did not include top log-probabilities for both 'True' and 'False' "
        "(saw: " + repr(tokens_seen[:3]) + "). LOTUS's helper-LM cascade cannot work without them. "
        "Check that Ollama is version 0.12.11 or newer."
    )


def embedding_proxy_frame(frame, instruction, dataset):
    """Return the rows ordered so LOTUS's embedding proxy lines up with them.

    LOTUS 1.2.4 gets the proxy scores from sem_search, which returns rows
    sorted by similarity, and then uses score number i for row number i of
    the ORIGINAL table. Unless the table is already in that sorted order,
    every score lands on the wrong row. So we sort the rows by similarity
    first, renumber them 0..n-1, rebuild the index in that order, and check
    that sem_search now returns them unchanged.
    """
    import lotus  # noqa: F401  (registers the .sem_index / .sem_search accessors)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    (INDEX_DIR / ".gitignore").write_text("*\n", encoding="utf-8")
    query = instruction.replace("{text}", "text")

    first_dir = str(INDEX_DIR / (dataset + "_original"))
    frame.attrs["index_dirs"] = {}
    frame = frame.sem_index("text", first_dir)
    ranked = frame.sem_search("text", query, K=len(frame), return_scores=True)

    sorted_frame = frame.loc[list(ranked.index)].reset_index(drop=True)
    sorted_frame.attrs["index_dirs"] = {}
    sorted_dir = str(INDEX_DIR / (dataset + "_sorted"))
    sorted_frame = sorted_frame.sem_index("text", sorted_dir)

    # Do what LOTUS does: score number i is used for row number i.
    check = sorted_frame.sem_search("text", query, K=len(sorted_frame), return_scores=True)
    scores_in_search_order = check["vec_scores_sim_score"].tolist()
    true_score_of_row = dict(zip(check.index, scores_in_search_order))
    for position in range(len(sorted_frame)):
        used_by_lotus = scores_in_search_order[position]
        actual = true_score_of_row[position]
        if abs(used_by_lotus - actual) > 1e-6:
            raise SkipRun("could not line up the embedding proxy scores with the rows (row "
                          + str(position) + " would get score " + str(used_by_lotus)
                          + " instead of " + str(actual) + ")")

    if min(scores_in_search_order) < 0:
        raise SkipRun(
            "some embedding similarity scores are negative (min "
            + str(round(min(scores_in_search_order), 4)) + "); "
            "LOTUS 1.2.4 takes their square root when sampling rows, which gives NaN and makes it crash"
        )
    return sorted_frame


def run_dataset(dataset, proxy, limit, parallel):
    import pandas as pd
    import lotus
    from lotus.types import CascadeArgs, ProxyModel

    main_lm, helper_lm = configure_lotus(proxy, parallel)
    if proxy == "helper":
        check_helper_logprobs(helper_lm)
    main_lm.reset_stats()
    helper_lm.reset_stats()

    rows = load_test_rows(dataset, limit)
    instruction = make_instruction(dataset)
    frame = pd.DataFrame(rows)

    if proxy == "helper":
        proxy_model = ProxyModel.HELPER_LM
    else:
        proxy_model = ProxyModel.EMBEDDING_MODEL
        frame = embedding_proxy_frame(frame, instruction, dataset)

    cascade_args = CascadeArgs(
        recall_target=0.9,
        precision_target=0.9,
        sampling_percentage=0.1,
        failure_probability=0.2,
        proxy_model=proxy_model,
        cascade_IS_random_seed=SEED,
    )

    print("\n" + dataset + ": " + str(len(frame)) + " rows, proxy=" + proxy, flush=True)
    print("instruction: " + instruction, flush=True)
    start = time.perf_counter()
    result, stats = frame.sem_filter(
        instruction,
        cascade_args=cascade_args,
        return_stats=True,
        return_all=True,
    )
    seconds = time.perf_counter() - start

    predictions = [bool(value) for value in result["_filter"]]
    labels = [bool(value) for value in result["label"]]
    report = classification_report(predictions, labels)
    learned = stats.get("cascade_args")

    record = {
        "source": "lotus",
        "lotus_version": lotus_version(),
        "proxy": proxy,
        "dataset": dataset,
        "rows": len(frame),
        "instruction": instruction,
        "main_model": MAIN_MODEL,
        "helper_model": HELPER_MODEL if proxy == "helper" else None,
        "embedding_model": EMBEDDING_MODEL if proxy == "embedding" else None,
        "resolved_by_helper": stats.get("filters_resolved_by_helper_model"),
        "resolved_by_large": stats.get("filters_resolved_by_large_model"),
        "threshold_sample_rows": int(cascade_args.sampling_percentage * len(frame)),
        "pos_threshold": getattr(learned, "filter_pos_cascade_threshold", None),
        "neg_threshold": getattr(learned, "filter_neg_cascade_threshold", None),
        "seconds": seconds,
        "main_lm_usage": usage(main_lm),
        "helper_lm_usage": usage(helper_lm),
        "predictions": [
            {"source_index": int(index), "label": label, "prediction": prediction}
            for index, label, prediction in zip(result["source_index"], labels, predictions)
        ],
        "logged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    record.update(report)
    print("  F1 {:.3f}  accuracy {:.3f}  helper resolved {}  large resolved {}  thresholds {} / {}  {:.0f}s".format(
        report["f1"], report["accuracy"], record["resolved_by_helper"], record["resolved_by_large"],
        record["pos_threshold"], record["neg_threshold"], seconds), flush=True)
    return record


def usage(lm):
    """Token counts LOTUS recorded for one model (empty dict if unavailable)."""
    stats = getattr(lm, "stats", None)
    result = {}
    for name in ("physical_usage", "virtual_usage"):
        value = getattr(stats, name, None)
        if dataclasses.is_dataclass(value):
            result[name] = dataclasses.asdict(value)
    return result


def lotus_version():
    from importlib.metadata import version

    return version("lotus-ai")


def read_log():
    records = []
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                records.append(json.loads(line))
    return records


def write_summary_csv():
    """Latest run of each (proxy, dataset, rows), plus an ALL row per (proxy, rows)."""
    latest = {}
    for record in read_log():
        if record.get("status") == "skipped":
            continue
        latest[(record["proxy"], record["dataset"], record["rows"])] = record

    columns = [
        "source", "lotus_version", "proxy", "dataset", "rows", "tp", "fp", "tn", "fn",
        "precision", "recall", "f1", "accuracy", "resolved_by_helper", "resolved_by_large",
        "threshold_sample_rows", "pos_threshold", "neg_threshold", "seconds", "logged_at",
    ]
    output = []
    groups = {}
    for key in sorted(latest, key=lambda k: (k[0], k[2], DATASET_ORDER.index(k[1]))):
        record = latest[key]
        output.append({name: record.get(name) for name in columns})
        groups.setdefault((record["proxy"], record["rows"]), []).append(record)

    for (proxy, rows), members in groups.items():
        if len(members) < 2:
            continue
        predictions = []
        labels = []
        for record in members:
            for item in record["predictions"]:
                predictions.append(item["prediction"])
                labels.append(item["label"])
        total = {
            "source": "lotus",
            "lotus_version": members[0]["lotus_version"],
            "proxy": proxy,
            "dataset": "ALL",
            "rows": len(predictions),
            "resolved_by_helper": sum(r["resolved_by_helper"] or 0 for r in members),
            "resolved_by_large": sum(r["resolved_by_large"] or 0 for r in members),
            "threshold_sample_rows": sum(r["threshold_sample_rows"] for r in members),
            "seconds": sum(r["seconds"] for r in members),
            "logged_at": max(r["logged_at"] for r in members),
        }
        total.update(classification_report(predictions, labels))
        output.append({name: total.get(name) for name in columns})

    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(output)
    print("\nwrote " + str(CSV_PATH.relative_to(ROOT)) + " and " + str(LOG_PATH.relative_to(ROOT)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--proxy", choices=["helper", "embedding"], default="helper",
                        help="helper = llama3.2:3b log-probs (default); embedding = all-minilm similarity")
    parser.add_argument("--datasets", default=",".join(DATASET_ORDER),
                        help="comma-separated, e.g. sms_spam or imdb,emotion")
    parser.add_argument("--limit", type=int, default=0, help="test rows per dataset (default: all 200)")
    parser.add_argument("--parallel", type=int, default=4,
                        help="requests LOTUS sends to Ollama at once (LOTUS default is 64, too many for a laptop)")
    args = parser.parse_args()

    datasets = [name.strip() for name in args.datasets.split(",") if name.strip()]
    for name in datasets:
        if name not in DATASET_ORDER:
            parser.error("unknown dataset " + repr(name) + "; choose from " + ", ".join(DATASET_ORDER))

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    skipped = []
    for dataset in datasets:
        try:
            record = run_dataset(dataset, args.proxy, args.limit, args.parallel)
        except SkipRun as reason:
            print("\nSKIPPED " + dataset + " (proxy=" + args.proxy + "): " + str(reason), flush=True)
            skipped.append(dataset)
            # Keep a note in the raw log so the skip is visible in the results.
            record = {
                "status": "skipped",
                "proxy": args.proxy,
                "dataset": dataset,
                "limit": args.limit,
                "reason": str(reason),
                "lotus_version": lotus_version(),
                "logged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        with LOG_PATH.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    write_summary_csv()
    if skipped:
        print("Skipped (see the reasons above): " + ", ".join(skipped))
    if len(skipped) == len(datasets):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
