"""semfilter: a three-tier semantic filter (embeddings -> small LLM -> large LLM).

This package only uses the Python standard library, so the same code can be
imported by normal Python scripts and by PL/Python functions inside PostgreSQL.

Modules:
    settings       default configuration and how to override it
    ollama_client  tiny HTTP client for the Ollama API (urllib)
    prompts        prompt templates
    confidence     turn model output into P(TRUE) and a confidence score
    classifier     ask one model about one text (or a batch of texts)
    calibration    choose thresholds on the dev split
    metrics        precision / recall / F1, calibration error, cost
    cascade        the routing logic shared by SQL and offline replay
    pg             glue code called from the PL/Python SQL functions
"""

__version__ = "0.1.0"
