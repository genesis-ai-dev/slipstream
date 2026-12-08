"""constrained_translation.llama_cpp_backend — LlamaCppBackend for llama-server / llama-swap.

Uses the llama.cpp HTTP API (directly or via llama-swap):

  POST {base_url}/v1/completions
    {model, prompt, max_tokens, temperature, stop, cache_prompt, [grammar]}

  GET {base_url}/v1/models (or /health)
    -> 200 when ready

  POST {base_url}/tokenize  (or /upstream/{model}/tokenize on llama-swap)
    {model, content} -> {tokens: [int, ...]}

  POST {base_url}/detokenize (or /upstream/{model}/detokenize on llama-swap)
    {model, tokens: [...]} -> {content: <str>}

Design decisions
----------------
- Implements BackendProtocol cleanly alongside VLLMBackend and FakeBackend.
- By default ``allow_unconstrained=False`` so passing an empty grammar raises
  BackendError (preserving invariant I7 unless explicitly running an A0
  unconstrained control arm).
- ``populate_token_ids=False`` by default so surface-only / support-pool runs
  make a single HTTP request per translation unit (zero /tokenize round trips).
- Stores per-thread ``last_timings`` (cache_n, prompt_ms, predicted_ms,
  predicted_per_second, cached_tokens) without breaking GenerationResult.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from typing import Any, Optional, Tuple
from urllib.parse import quote

import requests

from constrained_translation.protocol import GenerationResult
from constrained_translation.vllm_backend import BackendError

_GBNF_RULE_MAP: dict[str, str] = {
    "lex_core": "lex-core",
    "tok_unit": "tok-unit",
    "PUNCT": "punct",
    "attested_token": "attested-token",
    "unk_marker": "unk-marker",
    "morph_word": "morph-word",
    "morph_prefix": "morph-prefix",
    "morph_stem": "morph-stem",
    "morph_suffix": "morph-suffix",
}
_GBNF_TOKEN_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\b(' + "|".join(re.escape(k) for k in _GBNF_RULE_MAP) + r")\b"
)


def _to_llama_gbnf(grammar: str) -> str:
    """Convert XGrammar EBNF rule names to llama.cpp GBNF lowercase-hyphen names.

    String literals in double quotes (including escaped quotes/backslashes) are
    preserved verbatim.
    """
    return _GBNF_TOKEN_RE.sub(
        lambda m: _GBNF_RULE_MAP[m.group(1)] if m.group(1) else m.group(0),
        grammar,
    )


class LlamaCppBackend:
    """HTTP backend for llama.cpp ``llama-server`` or ``llama-swap``."""

    _decode_token_cache: OrderedDict[tuple[str, str, int], str] = OrderedDict()
    _DECODE_TOKEN_CACHE_MAX: int = 8192
    _cache_lock = threading.Lock()

    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: Tuple[float, float] = (10.0, 180.0),
        allow_unconstrained: bool = False,
        cache_prompt: bool = True,
        disable_thinking: bool = True,
        stop: Tuple[str, ...] = ("\n",),
        populate_token_ids: bool = False,
        extra_body: Optional[dict[str, Any]] = None,
    ) -> None:
        self.base_url: str = base_url.rstrip("/")
        self.model: str = model
        self.timeout: Tuple[float, float] = timeout
        self.allow_unconstrained: bool = allow_unconstrained
        self.cache_prompt: bool = cache_prompt
        self.disable_thinking: bool = disable_thinking
        self.stop: Tuple[str, ...] = tuple(stop)
        self.populate_token_ids: bool = populate_token_ids
        self.extra_body: dict[str, Any] = dict(extra_body) if extra_body else {}
        self._thread_local = threading.local()

    @property
    def last_timings(self) -> dict[str, Any]:
        """Return timing/cache telemetry from the calling thread's last generate()."""
        val = getattr(self._thread_local, "last_timings", None)
        return dict(val) if isinstance(val, dict) else {}

    def _post(self, path: str, payload: dict[str, Any], operation: str) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            resp = requests.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BackendError(operation, None, str(exc)) from exc

        if resp.status_code != 200:
            raise BackendError(operation, resp.status_code, resp.text)

        try:
            return resp.json()
        except Exception as exc:
            raise BackendError(operation, resp.status_code, resp.text) from exc

    def _post_with_upstream_fallback(
        self,
        direct_path: str,
        upstream_subpath: str,
        payload: dict[str, Any],
        operation: str,
    ) -> dict[str, Any]:
        """Try direct llama-server endpoint, falling back to llama-swap /upstream/{model}/..."""
        try:
            return self._post(direct_path, payload, operation)
        except BackendError as exc:
            if exc.status in (404, 405) and self.model:
                upstream_path = f"/upstream/{quote(self.model, safe='')}{upstream_subpath}"
                return self._post(upstream_path, payload, operation)
            raise

    def _get(self, path: str, operation: str) -> requests.Response:
        url = f"{self.base_url}{path}"
        try:
            return requests.get(url, timeout=self.timeout)
        except requests.RequestException as exc:
            raise BackendError(operation, None, str(exc)) from exc

    def generate(
        self,
        prompt: str,
        grammar: str,
        max_tokens: int,
        temperature: float = 0.0,
    ) -> GenerationResult:
        """Run constrained (or explicitly unconstrained) generation via /v1/completions."""
        if not grammar and not self.allow_unconstrained:
            raise BackendError(
                "generate",
                None,
                "Empty grammar is disallowed when allow_unconstrained=False",
            )

        t_start = time.monotonic()

        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "cache_prompt": self.cache_prompt,
        }
        if self.stop:
            payload["stop"] = list(self.stop)
        if grammar:
            payload["grammar"] = _to_llama_gbnf(grammar)
        if self.disable_thinking:
            # llama-server ignores unknown keys or honors reasoning_budget on supported builds.
            # On raw /v1/completions with models loaded via --reasoning off / --reasoning-budget 0,
            # this stays benign while signaling intent.
            payload.setdefault("reasoning_budget", 0)
        if self.extra_body:
            payload.update(self.extra_body)

        data = self._post("/v1/completions", payload, "generate")

        choices = data.get("choices")
        if not choices:
            raise BackendError("generate", None, f"Response has no choices: {data!r}")

        choice = choices[0]
        text = choice.get("text", "")

        raw_token_ids = choice.get("token_ids")
        if raw_token_ids is not None:
            token_ids = list(raw_token_ids)
        elif self.populate_token_ids:
            token_ids = self.tokenize(text)
        else:
            token_ids = []

        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        output_tokens = int(usage.get("completion_tokens", 0) or 0)
        prompt_details = usage.get("prompt_tokens_details") or {}
        cached_tokens = int(prompt_details.get("cached_tokens", 0) or 0)

        timings = dict(data.get("timings") or {})
        timings.setdefault("cached_tokens", cached_tokens)
        self._thread_local.last_timings = timings

        generation_ms = (time.monotonic() - t_start) * 1000.0
        return GenerationResult(
            text=text,
            token_ids=token_ids,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            generation_ms=generation_ms,
        )

    def tokenize(self, text: str) -> list[int]:
        """Tokenize *text* via llama-server /tokenize (or llama-swap upstream)."""
        payload = {
            "model": self.model,
            "content": text,
            "add_special": False,
        }
        data = self._post_with_upstream_fallback("/tokenize", "/tokenize", payload, "tokenize")
        if "tokens" not in data:
            raise BackendError("tokenize", None, f"Response missing 'tokens' key: {data!r}")
        return [int(t) for t in data["tokens"]]

    def decode_token(self, token_id: int) -> str:
        """Decode a single token_id using LRU cache."""
        cache_key = (self.base_url, self.model, token_id)
        with LlamaCppBackend._cache_lock:
            cached = LlamaCppBackend._decode_token_cache.get(cache_key)
            if cached is not None:
                LlamaCppBackend._decode_token_cache.move_to_end(cache_key)
                return cached

        result = self.decode_tokens([token_id])
        with LlamaCppBackend._cache_lock:
            LlamaCppBackend._decode_token_cache[cache_key] = result
            if len(LlamaCppBackend._decode_token_cache) > LlamaCppBackend._DECODE_TOKEN_CACHE_MAX:
                LlamaCppBackend._decode_token_cache.popitem(last=False)
        return result

    def decode_tokens(self, token_ids: list[int]) -> str:
        """Decode a sequence of token IDs via llama-server /detokenize."""
        if not token_ids:
            return ""
        payload = {
            "model": self.model,
            "tokens": list(token_ids),
        }
        data = self._post_with_upstream_fallback(
            "/detokenize", "/detokenize", payload, "decode_tokens"
        )
        if "content" in data:
            return str(data["content"])
        if "prompt" in data:
            return str(data["prompt"])
        raise BackendError(
            "decode_tokens",
            None,
            f"Response missing 'content'/'prompt' key: {data!r}",
        )

    def is_available(self) -> bool:
        """Return True if /v1/models or /health returns HTTP 200."""
        for path in ("/v1/models", "/health"):
            try:
                resp = self._get(path, "is_available")
                if resp.status_code == 200:
                    return True
            except BackendError:
                continue
        return False
