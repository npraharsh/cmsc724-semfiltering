"""Configuration for semfilter.

Settings are resolved in this order (later wins):

1. DEFAULTS below
2. environment variables named SEMFILTER_<NAME>  (e.g. SEMFILTER_OLLAMA_URL)
3. an overrides dict passed to load_settings()   (PL/Python passes the
   values of `SET semfilter.<name> = ...` here)
"""

import os


DEFAULTS = {
    # Where Ollama listens. Inside Docker this becomes
    # http://host.docker.internal:11434 (set in docker-compose.yml).
    "ollama_url": "http://localhost:11434",
    "timeout": 300,

    # Models used by each tier.
    "embed_model": "all-minilm",
    "small_model": "llama3.2:3b",
    "large_model": "llama3:latest",

    # Which tiers to run. See TIER_PLANS.
    "tiers": "full",

    # How Tier 2 measures confidence: "logprob" or "verbalized".
    "confidence_method": "logprob",

    # Reuse earlier model answers stored in sf_answer_cache.
    "use_cache": True,

    # Cache entries are keyed by this namespace too. A new namespace gives
    # an empty ("cold") cache without deleting anything, which is how the
    # cold/warm cache experiment works.
    "cache_namespace": "",

    # How many texts go into one LLM prompt in sem_filter_batch().
    "batch_size": 8,

    # Label written into the log tables so experiments can find their rows.
    "run_id": "default",

    # Long texts (IMDB reviews) are cut to this many characters before being
    # put into a prompt. This keeps latency predictable.
    "max_text_chars": 1500,

    # Used when no calibrated threshold exists for a predicate.
    "default_small_threshold": 0.9,
}


# Which tiers each plan uses, in order. The last tier always gives the
# final answer for anything that reaches it.
TIER_PLANS = {
    "full": [1, 2, 3],          # embeddings -> small LLM -> large LLM
    "small_large": [2, 3],      # small LLM -> large LLM
    "tier1_large": [1, 3],      # embeddings -> large LLM
    "tier1_small": [1, 2],      # embeddings -> small LLM (small is final)
    "small": [2],               # small LLM only
    "large": [3],               # large LLM only (the baseline)
}


CONFIDENCE_METHODS = ("logprob", "verbalized")


# Assumed prices in US dollars per 1 million tokens. We run everything
# locally, so these are NOT what we paid. They are rough public prices for
# hosted Llama models of similar size, used only to compare configurations
# on the same scale. Change them here if you want a different assumption.
PRICE_PER_MILLION_TOKENS = {
    "llama3.2:3b": {"input": 0.06, "output": 0.06},
    "llama3:latest": {"input": 0.20, "output": 0.20},
    "all-minilm": {"input": 0.01, "output": 0.0},
}


def _convert(name, value):
    """Convert a string setting to the type of its default value."""
    default = DEFAULTS.get(name)

    if value is None:
        return default

    if isinstance(default, bool):
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        return text in ("1", "true", "on", "yes", "t")

    if isinstance(default, int):
        return int(value)

    if isinstance(default, float):
        return float(value)

    return str(value)


def load_settings(overrides=None):
    """Return a dict with every setting resolved."""
    settings = dict(DEFAULTS)

    for name in DEFAULTS:
        env_name = "SEMFILTER_" + name.upper()
        if env_name in os.environ:
            settings[name] = _convert(name, os.environ[env_name])

    if overrides:
        for name, value in overrides.items():
            if name not in DEFAULTS:
                raise ValueError("Unknown semfilter setting: " + str(name))
            if value is None or value == "":
                continue
            settings[name] = _convert(name, value)

    if settings["tiers"] not in TIER_PLANS:
        raise ValueError(
            "semfilter.tiers must be one of "
            + ", ".join(sorted(TIER_PLANS))
            + "; got " + repr(settings["tiers"])
        )

    if settings["confidence_method"] not in CONFIDENCE_METHODS:
        raise ValueError(
            "semfilter.confidence_method must be 'logprob' or 'verbalized'; got "
            + repr(settings["confidence_method"])
        )

    if settings["batch_size"] < 1:
        raise ValueError("semfilter.batch_size must be at least 1")

    return settings
