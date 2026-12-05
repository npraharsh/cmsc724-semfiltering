"""Quick check that semfilter can talk to Ollama.

Run from the repo root:
    python scripts/smoke_ollama.py

It makes a handful of real calls (embeddings, small and large model, both
confidence methods, one batch) and prints what came back.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from semfilter import prompts  # noqa: E402
from semfilter.cascade import cosine_similarity  # noqa: E402
from semfilter.classifier import classify, classify_batch  # noqa: E402
from semfilter.ollama_client import OllamaClient  # noqa: E402
from semfilter.settings import load_settings  # noqa: E402


def main():
    settings = load_settings()
    client = OllamaClient(settings["ollama_url"], settings["timeout"])
    predicate = "The reviewer enjoyed the movie."
    texts = [
        "I absolutely loved this movie. The acting was amazing.",
        "The movie was boring and I almost fell asleep.",
        "I would definitely recommend this movie to my friends.",
    ]

    print("== Embeddings (" + settings["embed_model"] + ")")
    vectors, info = client.embed(settings["embed_model"], [predicate] + texts)
    print("dimensions:", len(vectors[0]), " seconds:", round(info["seconds"], 3))
    for text, vector in zip(texts, vectors[1:]):
        print("  cos =", round(cosine_similarity(vectors[0], vector), 4), "|", text)

    for model in (settings["small_model"], settings["large_model"]):
        for method in ("logprob", "verbalized"):
            print("\n== " + model + " / " + method)
            for text in texts:
                judgment = classify(client, model, text, predicate, method)
                print(
                    "  label=" + str(judgment.label),
                    "p_true=" + str(None if judgment.p_true is None else round(judgment.p_true, 4)),
                    "secs=" + str(round(judgment.seconds, 2)),
                    "raw=" + repr(judgment.raw_text),
                )

    print("\n== Batch of 3, small model, logprob")
    for judgment in classify_batch(client, settings["small_model"], texts, predicate, "logprob"):
        print("  p_true=" + str(judgment.p_true), "raw=" + repr(judgment.raw_text))

    print("\n== Negated predicate from the large model")
    result = client.generate(settings["large_model"], prompts.negation_prompt(predicate), num_predict=40)
    print("  " + result["text"].strip())


if __name__ == "__main__":
    main()
