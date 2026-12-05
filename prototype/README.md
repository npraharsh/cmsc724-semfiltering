# Prototype (intermediate checkpoint)

These are the original scripts from the intermediate checkpoint. They are kept
**for reference only**; the real implementation now lives in `semfilter/` and
`sql/`.

| File | What it did |
|---|---|
| `embeddings.py` | Embedded the 5 sample reviews with sentence-transformers `all-MiniLM-L6-v2`. |
| `similarity.py` | Ranked reviews by cosine similarity to one predicate. |
| `classifier.py` | Asked `llama3.2:3b` for TRUE/FALSE per review. |
| `compare_models.py` | Ran the 3B and 8B models side by side. |
| `cascade.py` | Diagnostic three-tier pipeline (review 4 was escalated by a hardcoded rule, not confidence). |

`results/` holds the CSVs those scripts wrote.

The scripts expect to be run from the repo root with the old dependencies
(`sentence-transformers`, `requests`, `psycopg`). They are not used by the new
code or tests.
