"""Ask one LLM whether a text satisfies a predicate.

A Judgment records the model's answer and what the call cost. For batch
calls, tokens and seconds are split evenly across the items so that
per-item costs still add up to the true total.
"""

from dataclasses import asdict, dataclass

from . import confidence as conf
from . import prompts


@dataclass
class Judgment:
    model: str
    method: str                 # "logprob" or "verbalized"
    p_true: float = None        # None means the answer could not be parsed
    prompt_tokens: float = 0.0
    output_tokens: float = 0.0
    seconds: float = 0.0
    batch_size: int = 1
    raw_text: str = ""
    from_cache: bool = False

    @property
    def parsed(self):
        return self.p_true is not None

    @property
    def label(self):
        """TRUE/FALSE answer. An unparseable answer counts as FALSE."""
        if self.p_true is None:
            return False
        return self.p_true >= 0.5

    @property
    def confidence(self):
        return conf.confidence_of(self.p_true)

    def to_dict(self):
        return asdict(self)


def classify(client, model, text, predicate, method="logprob", max_chars=1500):
    """Classify a single text with one model call."""
    if method == "verbalized":
        prompt = prompts.verbalized_prompt(text, predicate, max_chars)
        result = client.generate(model, prompt, logprobs=False, num_predict=24)
        p_true = conf.parse_verbalized(result["text"])
    else:
        prompt = prompts.single_prompt(text, predicate, max_chars)
        result = client.generate(model, prompt, logprobs=True, top_logprobs=10, num_predict=4)
        positions = conf.answer_positions(result["logprobs"])
        if positions:
            p_true = positions[0]
        else:
            p_true = conf.p_true_from_text(result["text"])

    return Judgment(
        model=model,
        method=method,
        p_true=p_true,
        prompt_tokens=result["prompt_tokens"],
        output_tokens=result["output_tokens"],
        seconds=result["seconds"],
        batch_size=1,
        raw_text=result["text"].strip()[:200],
    )


def classify_batch(client, model, texts, predicate, method="logprob", max_chars=1500):
    """Classify several texts with ONE model call.

    Returns a list of Judgments in the same order as `texts`. Items whose
    line could not be parsed get p_true=None (the cascade escalates them,
    or treats them as FALSE at the last tier).
    """
    texts = list(texts)
    if len(texts) == 0:
        return []
    if len(texts) == 1:
        return [classify(client, model, texts[0], predicate, method, max_chars)]

    prompt = prompts.batch_prompt(texts, predicate, method, max_chars)
    # Roughly 8 output tokens per line, plus some slack.
    budget = 12 * len(texts) + 16

    if method == "verbalized":
        result = client.generate(model, prompt, logprobs=False, num_predict=budget)
        values = conf.parse_batch_verbalized(result["text"], len(texts))
    else:
        result = client.generate(model, prompt, logprobs=True, top_logprobs=10, num_predict=budget)
        values = _batch_values_from_logprobs(result, len(texts))

    count = len(texts)
    judgments = []
    for value in values:
        judgments.append(
            Judgment(
                model=model,
                method=method,
                p_true=value,
                prompt_tokens=result["prompt_tokens"] / count,
                output_tokens=result["output_tokens"] / count,
                seconds=result["seconds"] / count,
                batch_size=count,
                raw_text=result["text"].strip()[:200],
            )
        )
    return judgments


def _batch_values_from_logprobs(result, count):
    """Match answer tokens to items.

    We first parse the text to see which item numbers were answered. If the
    model answered every item in order, the k-th TRUE/FALSE token belongs to
    item k and we can use its probability. Otherwise we fall back to the
    parsed hard labels (p_true of 1.0 or 0.0) and mark the rest unparsed.
    """
    labels = conf.parse_batch_labels(result["text"], count)
    positions = conf.answer_positions(result["logprobs"])

    all_answered = all(value is not None for value in labels)
    if not all_answered or len(positions) != count:
        return labels

    # Sanity check: each token probability must agree with the parsed word.
    for p_true, label in zip(positions, labels):
        if (p_true >= 0.5) != (label >= 0.5):
            return labels
    return positions
