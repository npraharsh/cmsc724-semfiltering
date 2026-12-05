"""Download, sample and load the labeled evaluation datasets.

Each dataset becomes ONE yes/no predicate:

    imdb      "The review expresses a positive opinion of the movie."
    ag_news   "The news article is about sports."
    emotion   "The writer is expressing joy or happiness."
    sms_spam  "The message is spam ..."

Steps (run from the repo root):

    python scripts/load_data.py download   # fetch + sample -> data/*.csv
    python scripts/load_data.py load       # CSVs -> PostgreSQL + embeddings
    python scripts/load_data.py            # both

`download` uses the public Hugging Face datasets-server JSON API with
urllib. The sampled CSVs are committed to the repo, so classmates normally
only need `load`. Sampling is deterministic (fixed seed).
"""

import argparse
import csv
import json
import random
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from semfilter.ollama_client import OllamaClient  # noqa: E402
from semfilter.settings import load_settings  # noqa: E402

DATA_DIR = ROOT / "data"
API = "https://datasets-server.huggingface.co/rows"
SEED = 724
DEV_SIZE = 100
TEST_SIZE = 200
PAGES_TO_FETCH = 10      # 10 random pages x 100 rows = candidate pool
PAGE_LENGTH = 100

# positive_label: which class id counts as TRUE for the predicate.
# positive_fraction: share of TRUE rows in our sample. Rare classes (spam,
# sports) are over-sampled to 30% so precision/recall are not computed on a
# handful of positives. This means our samples are NOT the natural class
# balance of each dataset.
DATASETS = {
    "imdb": {
        "hf_dataset": "stanfordnlp/imdb",
        "config": "plain_text",
        "split": "test",
        "text_field": "text",
        "positive_label": 1,
        "positive_fraction": 0.5,
        "predicate": "The review expresses a positive opinion of the movie.",
    },
    "ag_news": {
        "hf_dataset": "fancyzhx/ag_news",
        "config": "default",
        "split": "test",
        "text_field": "text",
        "positive_label": 1,     # Sports
        "positive_fraction": 0.3,
        "predicate": "The news article is about sports.",
    },
    "emotion": {
        "hf_dataset": "dair-ai/emotion",
        "config": "split",
        "split": "test",
        "text_field": "text",
        "positive_label": 1,     # joy
        "positive_fraction": 0.35,
        "predicate": "The writer is expressing joy or happiness.",
    },
    "sms_spam": {
        "hf_dataset": "ucirvine/sms_spam",
        "config": "plain_text",
        "split": "train",        # the only split this dataset has
        "text_field": "sms",
        "positive_label": 1,     # spam
        "positive_fraction": 0.3,
        "predicate": "The message is spam, such as an advertisement, prize offer, or scam.",
    },
}


# ---------------------------------------------------------------------------
# download
# ---------------------------------------------------------------------------

def fetch_page(spec, offset):
    query = urllib.parse.urlencode({
        "dataset": spec["hf_dataset"],
        "config": spec["config"],
        "split": spec["split"],
        "offset": offset,
        "length": PAGE_LENGTH,
    })
    request = urllib.request.Request(API + "?" + query, headers={"User-Agent": "semfilter-course-project"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.loads(response.read().decode("utf-8"))
        except Exception as error:  # network hiccup or rate limit (HTTP 429)
            wait = 20 * (attempt + 1)
            print("    retrying in", wait, "s:", error)
            time.sleep(wait)
    raise RuntimeError("Could not download page at offset " + str(offset))


def clean_text(text):
    text = text.replace("<br />", " ").replace("<br/>", " ")
    return " ".join(text.split())


def download_dataset(name, spec):
    rng = random.Random(SEED + sum(ord(c) for c in name))

    first = fetch_page(spec, 0)
    total = first["num_rows_total"]
    page_starts = list(range(0, total - PAGE_LENGTH + 1, PAGE_LENGTH))
    chosen_starts = sorted(rng.sample(page_starts, min(PAGES_TO_FETCH, len(page_starts))))

    pool = []
    for start in chosen_starts:
        page = first if start == 0 else fetch_page(spec, start)
        for item in page["rows"]:
            row = item["row"]
            pool.append({
                "source_index": item["row_idx"],
                "text": clean_text(row[spec["text_field"]]),
                "label": row["label"] == spec["positive_label"],
            })
        print("   ", name, "fetched rows", start, "to", start + PAGE_LENGTH - 1)
        time.sleep(3)  # be polite: the API rate-limits bursts

    positives = [r for r in pool if r["label"]]
    negatives = [r for r in pool if not r["label"]]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    sample_size = DEV_SIZE + TEST_SIZE
    dev_pos = round(DEV_SIZE * spec["positive_fraction"])
    test_pos = round(TEST_SIZE * spec["positive_fraction"])
    need_pos = dev_pos + test_pos
    need_neg = sample_size - need_pos
    if len(positives) < need_pos or len(negatives) < need_neg:
        raise RuntimeError(name + ": not enough rows in the candidate pool; increase PAGES_TO_FETCH")

    dev = positives[:dev_pos] + negatives[:DEV_SIZE - dev_pos]
    test = positives[dev_pos:need_pos] + negatives[DEV_SIZE - dev_pos:need_neg]
    rng.shuffle(dev)
    rng.shuffle(test)

    rows = []
    for split, members in (("dev", dev), ("test", test)):
        for row in members:
            rows.append({
                "dataset": name,
                "split": split,
                "source_index": row["source_index"],
                "label": "true" if row["label"] else "false",
                "text": row["text"],
            })
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dataset", "split", "source_index", "label", "text"])
        writer.writeheader()
        writer.writerows(rows)


def command_download(refresh):
    DATA_DIR.mkdir(exist_ok=True)
    for name, spec in DATASETS.items():
        path = DATA_DIR / (name + ".csv")
        if path.exists() and not refresh:
            print("exists, skipping:", path.relative_to(ROOT))
            continue
        print("downloading", name, "from", spec["hf_dataset"])
        rows = download_dataset(name, spec)
        write_csv(path, rows)
        positives = sum(1 for r in rows if r["label"] == "true")
        print("  wrote", len(rows), "rows (" + str(positives) + " TRUE) to", path.relative_to(ROOT))


# ---------------------------------------------------------------------------
# load
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS sf_datasets (
    dataset    TEXT PRIMARY KEY,
    predicate  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS sf_items (
    id            SERIAL PRIMARY KEY,
    dataset       TEXT NOT NULL REFERENCES sf_datasets (dataset),
    split         TEXT NOT NULL CHECK (split IN ('dev', 'test')),
    source_index  INT NOT NULL,
    label         BOOLEAN NOT NULL,
    text          TEXT NOT NULL,
    embedding     VECTOR(384),
    UNIQUE (dataset, source_index)
);
"""


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def command_load(dsn):
    import psycopg  # only needed for this step

    settings = load_settings()
    client = OllamaClient(settings["ollama_url"], settings["timeout"])

    with psycopg.connect(dsn) as conn:
        conn.execute(SCHEMA)
        for name, spec in DATASETS.items():
            path = DATA_DIR / (name + ".csv")
            if not path.exists():
                raise SystemExit("Missing " + str(path) + "; run the download step first.")
            rows = read_csv(path)

            conn.execute(
                """
                INSERT INTO sf_datasets (dataset, predicate) VALUES (%s, %s)
                ON CONFLICT (dataset) DO UPDATE SET predicate = EXCLUDED.predicate
                """,
                (name, spec["predicate"]),
            )
            with conn.cursor() as cur:
                for row in rows:
                    cur.execute(
                        """
                        INSERT INTO sf_items (dataset, split, source_index, label, text)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (dataset, source_index) DO NOTHING
                        """,
                        (name, row["split"], int(row["source_index"]), row["label"] == "true", row["text"]),
                    )
            conn.commit()
            print("loaded", len(rows), "rows for", name)

        # Embed every item that has no embedding yet, 32 at a time.
        missing = conn.execute("SELECT id, text FROM sf_items WHERE embedding IS NULL ORDER BY id").fetchall()
        print("embedding", len(missing), "items with", settings["embed_model"])
        for start in range(0, len(missing), 32):
            chunk = missing[start:start + 32]
            vectors, _ = client.embed(settings["embed_model"], [text for _, text in chunk])
            with conn.cursor() as cur:
                for (item_id, _), vector in zip(chunk, vectors):
                    literal = "[" + ",".join(repr(float(v)) for v in vector) + "]"
                    cur.execute("UPDATE sf_items SET embedding = %s::vector WHERE id = %s", (literal, item_id))
            conn.commit()
        print("done")

        summary = conn.execute(
            """
            SELECT dataset, split, count(*), sum(label::int), count(embedding)
            FROM sf_items GROUP BY dataset, split ORDER BY dataset, split
            """
        ).fetchall()
        print("\ndataset    split  rows  TRUE  embedded")
        for dataset, split, rows, positives, embedded in summary:
            print(dataset.ljust(10), split.ljust(5), str(rows).rjust(5), str(positives).rjust(5), str(embedded).rjust(9))


DEFAULT_DSN = "host=localhost port=5433 dbname=semantic_filter user=postgres password=postgres"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="all", choices=["download", "load", "all"])
    parser.add_argument("--refresh", action="store_true", help="re-download even if the CSV exists")
    parser.add_argument("--dsn", default=DEFAULT_DSN)
    args = parser.parse_args()

    if args.command in ("download", "all"):
        command_download(args.refresh)
    if args.command in ("load", "all"):
        command_load(args.dsn)


if __name__ == "__main__":
    main()
