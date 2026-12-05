"""Prompt templates.

All prompts ask for the literal words TRUE / FALSE so that, for the log-prob
method, we can read the probability of those two tokens directly.
"""


def shorten(text, max_chars):
    """Cut long texts so prompts stay a predictable size."""
    text = " ".join(str(text).split())
    if max_chars and len(text) > max_chars:
        return text[:max_chars] + " ..."
    return text


def single_prompt(text, predicate, max_chars=1500):
    """Ask for one word: TRUE or FALSE. Used with the log-prob method."""
    return (
        "You are a semantic filter for a database.\n"
        "Decide whether the text satisfies the statement.\n\n"
        "Statement: " + predicate + "\n"
        "Text: " + shorten(text, max_chars) + "\n\n"
        "Answer with exactly one word: TRUE or FALSE."
    )


def verbalized_prompt(text, predicate, max_chars=1500):
    """Ask for the answer plus a self-reported confidence from 0 to 100."""
    return (
        "You are a semantic filter for a database.\n"
        "Decide whether the text satisfies the statement.\n\n"
        "Statement: " + predicate + "\n"
        "Text: " + shorten(text, max_chars) + "\n\n"
        "Reply in exactly this format and nothing else:\n"
        "ANSWER: TRUE or FALSE\n"
        "CONFIDENCE: a number from 0 to 100 saying how sure you are"
    )


def batch_prompt(texts, predicate, method="logprob", max_chars=1500):
    """Put several texts into one prompt, numbered from 1."""
    lines = [
        "You are a semantic filter for a database.",
        "For EACH numbered text, decide whether it satisfies the statement.",
        "",
        "Statement: " + predicate,
        "",
    ]
    for number, text in enumerate(texts, start=1):
        lines.append("Text " + str(number) + ": " + shorten(text, max_chars))
    lines.append("")

    if method == "verbalized":
        lines.append(
            "Reply with one line per text, in order, in exactly this format "
            "and nothing else:"
        )
        lines.append("<number>: TRUE or FALSE, <confidence 0-100>")
        lines.append("Example: 1: TRUE, 90")
    else:
        lines.append(
            "Reply with one line per text, in order, in exactly this format "
            "and nothing else:"
        )
        lines.append("<number>: TRUE or FALSE")
        lines.append("Example: 1: TRUE")

    return "\n".join(lines)


def negation_prompt(predicate):
    """Ask the large model to write the opposite of a predicate (once)."""
    return (
        "Write the opposite of the following statement as one short, plain "
        "sentence in the same style. Do not just add the word 'not' if a "
        "more natural opposite exists. Output only the sentence.\n\n"
        "Statement: " + predicate
    )
