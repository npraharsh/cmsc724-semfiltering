"""Test doubles: a fake Ollama client and a fake PL/Python `plpy` object."""

import math
import re


def logprob_entry(token, p_true):
    """One generated token with TRUE/FALSE alternatives in top_logprobs."""
    p_true = min(max(p_true, 1e-9), 1 - 1e-9)
    return {
        "token": token,
        "logprob": math.log(p_true if token == "TRUE" else 1 - p_true),
        "top_logprobs": [
            {"token": "TRUE", "logprob": math.log(p_true)},
            {"token": "FALSE", "logprob": math.log(1 - p_true)},
        ],
    }


class FakeClient:
    """Answers by looking up `answers[text]` = p_true (default 0.5).

    Single prompts get one TRUE/FALSE token; batch prompts get one line per
    item. Every call is recorded in self.calls.
    """

    def __init__(self, answers=None, verbal_confidence=90):
        self.answers = answers or {}
        self.verbal_confidence = verbal_confidence
        self.calls = []

    def _p(self, text):
        for key, value in self.answers.items():
            if key in text:
                return value
        return 0.5

    def generate(self, model, prompt, logprobs=False, top_logprobs=5, num_predict=None):
        self.calls.append({"model": model, "prompt": prompt})

        texts = []
        for line in prompt.splitlines():
            if line.startswith("Text: "):
                texts.append(line[len("Text: "):])
            elif line.startswith("Text ") and ": " in line:
                texts.append(line.split(": ", 1)[1])

        if len(texts) == 1 and "ANSWER:" not in prompt and "<number>" not in prompt:
            p_true = self._p(texts[0])
            word = "TRUE" if p_true >= 0.5 else "FALSE"
            text = word
            entries = [logprob_entry(word, p_true)]
        elif len(texts) == 1:
            p_true = self._p(texts[0])
            word = "TRUE" if p_true >= 0.5 else "FALSE"
            text = "ANSWER: " + word + "\nCONFIDENCE: " + str(self.verbal_confidence)
            entries = []
        else:
            lines = []
            entries = []
            for number, item in enumerate(texts, start=1):
                p_true = self._p(item)
                word = "TRUE" if p_true >= 0.5 else "FALSE"
                if "confidence 0-100" in prompt:
                    lines.append(str(number) + ": " + word + ", " + str(self.verbal_confidence))
                else:
                    lines.append(str(number) + ": " + word)
                entries.append({"token": str(number), "logprob": 0.0, "top_logprobs": []})
                entries.append({"token": ":", "logprob": 0.0, "top_logprobs": []})
                entries.append(logprob_entry(word, p_true))
            text = "\n".join(lines)

        return {
            "text": text,
            "logprobs": entries if logprobs else [],
            "prompt_tokens": 50 * max(len(texts), 1),
            "output_tokens": 2 * max(len(texts), 1),
            "seconds": 0.01,
            "load_seconds": 0.0,
        }

    def embed(self, model, texts):
        vectors = []
        for text in texts:
            # Deterministic tiny "embedding" padded to 384 dimensions.
            positive = 1.0 if "good" in text else 0.0
            negative = 1.0 if "bad" in text else 0.0
            vectors.append([positive, negative, 0.1] + [0.0] * 381)
        return vectors, {"prompt_tokens": 5 * len(texts), "seconds": 0.001}

    def unload(self, model):
        pass


class FakePlpy:
    """Just enough of PL/Python's plpy for semfilter.pg.

    prepare() returns the SQL text; execute() looks at the SQL and acts on
    in-memory tables.
    """

    def __init__(self, settings=None, thresholds=None):
        self.settings = settings or {}
        self.thresholds = thresholds or {}
        self.answer_cache = {}
        self.embedding_cache = {}
        self.llm_calls = []
        self.decisions = []

    def prepare(self, query, types=None):
        return query

    def error(self, message):
        raise RuntimeError(message)

    def execute(self, plan, args=None):
        query = " ".join(plan.split())
        args = args or []

        if query.startswith("SELECT current_setting"):
            row = {}
            for name in re.findall(r" AS (\w+)", query):
                row[name] = self.settings.get(name)
            return [row]

        if "FROM sf_thresholds" in query:
            row = self.thresholds.get(args[0])
            return [row] if row else []

        if query.startswith("SELECT p_true FROM sf_answer_cache"):
            value = self.answer_cache.get(tuple(args))
            return [] if value is None else [{"p_true": value}]

        if query.startswith("INSERT INTO sf_answer_cache"):
            self.answer_cache.setdefault(tuple(args[:5]), args[5])
            return []

        if query.startswith("SELECT embedding::text"):
            value = self.embedding_cache.get(tuple(args))
            return [] if value is None else [{"e": value}]

        if query.startswith("INSERT INTO sf_embedding_cache"):
            self.embedding_cache[(args[0], args[1])] = args[2]
            return []

        if query.startswith("SELECT 1 - ("):
            a = [float(x) for x in args[0].strip("[]").split(",")]
            b = [float(x) for x in args[1].strip("[]").split(",")]
            dot = sum(x * y for x, y in zip(a, b))
            norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
            return [{"s": dot / norm if norm else 0.0}]

        if query.startswith("INSERT INTO sf_llm_calls"):
            self.llm_calls.append(args)
            return []

        if query.startswith("INSERT INTO sf_decisions"):
            self.decisions.append(args)
            return []

        raise AssertionError("FakePlpy does not understand: " + query)
