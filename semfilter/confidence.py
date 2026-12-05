"""Turn raw model output into P(TRUE).

Every method produces p_true, the model's probability that the answer is
TRUE. From that:
    label      = p_true >= 0.5
    confidence = max(p_true, 1 - p_true)   (between 0.5 and 1)

Two methods:
    logprob     read the probabilities of the TRUE / FALSE tokens from
                Ollama's top_logprobs
    verbalized  ask the model to write a confidence number 0-100
"""

import math
import re


def token_kind(token):
    """Return "TRUE", "FALSE" or None for a single token string."""
    # Llama 3 tokenizers keep "TRUE" / "FALSE" (and " True", "true", ...)
    # as single tokens, so we only need to match whole words here.
    cleaned = token.strip().strip("*.,:;\"'").upper()
    if cleaned == "TRUE":
        return "TRUE"
    if cleaned == "FALSE":
        return "FALSE"
    return None


def p_true_from_top_logprobs(top_logprobs):
    """Normalise the probability mass of TRUE vs FALSE tokens.

    top_logprobs is a list of {"token": str, "logprob": float}.
    Returns a float in [0, 1], or None if neither word is present.
    """
    mass_true = 0.0
    mass_false = 0.0

    for entry in top_logprobs:
        kind = token_kind(entry.get("token", ""))
        probability = math.exp(entry.get("logprob", -1e9))
        if kind == "TRUE":
            mass_true += probability
        elif kind == "FALSE":
            mass_false += probability

    total = mass_true + mass_false
    if total <= 0.0:
        return None
    return mass_true / total


def answer_positions(logprobs):
    """Find each generated TRUE/FALSE token, in order.

    logprobs is Ollama's list of generated tokens. Returns a list of
    p_true values, one per answer word found. For a single-item prompt we
    use the first one; for a batch prompt we expect one per item.
    """
    results = []
    for entry in logprobs:
        kind = token_kind(entry.get("token", ""))
        if kind is None:
            continue

        top = entry.get("top_logprobs") or []
        p_true = p_true_from_top_logprobs(top)

        if p_true is None:
            # The chosen token is TRUE/FALSE but the alternatives list did
            # not include the other word. Fall back to the chosen token's
            # own probability.
            chosen = math.exp(entry.get("logprob", 0.0))
            p_true = chosen if kind == "TRUE" else 1.0 - chosen

        results.append(p_true)
    return results


def p_true_from_text(text):
    """Fallback when there are no logprobs: read the first TRUE/FALSE word."""
    match = re.search(r"\b(TRUE|FALSE)\b", text.upper())
    if match is None:
        return None
    return 1.0 if match.group(1) == "TRUE" else 0.0


def parse_verbalized(text):
    """Parse "ANSWER: TRUE / CONFIDENCE: 85" style output.

    Returns p_true, or None if the answer cannot be found. If the answer is
    present but the confidence is missing, we assume 50 (i.e. unsure),
    which makes the cascade escalate.
    """
    upper = text.upper()

    answer_match = re.search(r"ANSWER\s*:\s*\**\s*(TRUE|FALSE)", upper)
    if answer_match is None:
        answer_match = re.search(r"\b(TRUE|FALSE)\b", upper)
    if answer_match is None:
        return None
    answer_is_true = answer_match.group(1) == "TRUE"

    confidence = 50.0
    confidence_match = re.search(r"CONFIDENCE\s*:\s*\**\s*(\d+(?:\.\d+)?)", upper)
    if confidence_match is not None:
        confidence = float(confidence_match.group(1))

    return verbalized_to_p_true(answer_is_true, confidence)


def verbalized_to_p_true(answer_is_true, confidence_0_100):
    """Convert (answer, stated confidence) to p_true."""
    confidence = min(max(confidence_0_100, 0.0), 100.0) / 100.0
    # A stated confidence below 50% for the chosen answer makes no sense;
    # treat it as 50% (unsure) rather than flipping the answer.
    confidence = max(confidence, 0.5)
    if answer_is_true:
        return confidence
    return 1.0 - confidence


def parse_batch_verbalized(text, expected_count):
    """Parse lines like "3: TRUE, 80". Returns a list (None where missing)."""
    results = [None] * expected_count
    pattern = re.compile(r"^\s*(?:TEXT\s*)?(\d+)\s*[:.)-]\s*\**\s*(TRUE|FALSE)\**\s*[,;]?\s*(\d+(?:\.\d+)?)?")

    for line in text.upper().splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        index = int(match.group(1)) - 1
        if index < 0 or index >= expected_count:
            continue
        if results[index] is not None:
            continue
        answer_is_true = match.group(2) == "TRUE"
        confidence = 50.0
        if match.group(3) is not None:
            confidence = float(match.group(3))
        results[index] = verbalized_to_p_true(answer_is_true, confidence)

    return results


def parse_batch_labels(text, expected_count):
    """Parse lines like "3: TRUE". Returns a list of 1.0/0.0/None."""
    results = [None] * expected_count
    pattern = re.compile(r"^\s*(?:TEXT\s*)?(\d+)\s*[:.)-]\s*\**\s*(TRUE|FALSE)")

    for line in text.upper().splitlines():
        match = pattern.match(line)
        if match is None:
            continue
        index = int(match.group(1)) - 1
        if 0 <= index < expected_count and results[index] is None:
            results[index] = 1.0 if match.group(2) == "TRUE" else 0.0

    return results


def confidence_of(p_true):
    """Confidence in the predicted label (0.5 = coin flip, 1.0 = certain)."""
    if p_true is None:
        return 0.0
    return max(p_true, 1.0 - p_true)
