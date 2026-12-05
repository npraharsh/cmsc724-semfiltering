"""A very small Ollama HTTP client built on urllib (no third-party packages)."""

import json
import time
import urllib.error
import urllib.request


class OllamaError(RuntimeError):
    """Raised when Ollama cannot be reached or returns an error."""


class OllamaClient:
    def __init__(self, base_url="http://localhost:11434", timeout=300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _post(self, path, payload):
        url = self.base_url + path
        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            raise OllamaError(
                "Ollama returned HTTP " + str(error.code) + " for " + path + ": " + detail
            ) from error
        except urllib.error.URLError as error:
            raise OllamaError(
                "Could not reach Ollama at " + url + ": " + str(error.reason)
            ) from error
        except (TimeoutError, ConnectionError) as error:
            # A slow CPU-only model can exceed the timeout; report it the
            # same way as other Ollama problems so callers can retry.
            raise OllamaError(
                "Ollama request to " + url + " failed: " + repr(error)
            ) from error

        return json.loads(raw)

    def generate(self, model, prompt, logprobs=False, top_logprobs=5, num_predict=None):
        """Run one non-streaming completion.

        Returns a dict with:
            text           the model's answer
            logprobs       list of {"token", "logprob", "top_logprobs"} or []
            prompt_tokens  number of input tokens
            output_tokens  number of generated tokens
            seconds        wall-clock time of the HTTP request
            load_seconds   time Ollama spent loading the model (0 if warm)
        """
        options = {"temperature": 0, "seed": 0}
        if num_predict is not None:
            options["num_predict"] = num_predict

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": options,
            # Keep the model in memory between calls during experiments.
            "keep_alive": "30m",
        }
        if logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = top_logprobs

        start = time.perf_counter()
        data = self._post("/api/generate", payload)
        seconds = time.perf_counter() - start

        return {
            "text": data.get("response", ""),
            "logprobs": data.get("logprobs") or [],
            "prompt_tokens": data.get("prompt_eval_count", 0) or 0,
            "output_tokens": data.get("eval_count", 0) or 0,
            "seconds": seconds,
            "load_seconds": (data.get("load_duration", 0) or 0) / 1e9,
        }

    def unload(self, model):
        """Ask Ollama to free a model's memory (does not delete the model).

        On a machine with little RAM, keeping the small and large model
        loaded at the same time causes swapping, so long jobs unload one
        before using the other.
        """
        self._post("/api/generate", {"model": model, "keep_alive": 0})

    def embed(self, model, texts):
        """Embed a list of strings. Returns (list of vectors, info dict)."""
        if isinstance(texts, str):
            texts = [texts]

        start = time.perf_counter()
        data = self._post("/api/embed", {"model": model, "input": list(texts), "truncate": True})
        seconds = time.perf_counter() - start

        vectors = data.get("embeddings")
        if not vectors or len(vectors) != len(texts):
            raise OllamaError("Ollama /api/embed returned an unexpected response")

        info = {
            "prompt_tokens": data.get("prompt_eval_count", 0) or 0,
            "seconds": seconds,
        }
        return vectors, info
