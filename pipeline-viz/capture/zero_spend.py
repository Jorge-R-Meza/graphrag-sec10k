"""Egress tripwire: make accidental completion spend structurally impossible.

Every chat/report/summarize call in graphrag funnels through litellm's module
attributes (graphrag-llm/.../lite_llm_completion.py:265/:291). The cache
middleware (with_cache) returns on a hit BEFORE reaching litellm, so
monkeypatching litellm.completion / litellm.acompletion turns any cache MISS
into a loud CacheMissError instead of a network call. Provider-agnostic and
independent of cache-key logic — if a call would spend, it dies instead.

Embeddings (litellm.embedding/aembedding) are tripwired only in strict mode:
a single fresh query embedding is a legitimate tiny cost for query traces, and
the index-replay path never runs the embeddings workflow at all. The workspace
embeds with a local sentence_transformers model, which is CPU-only anyway.
"""

from __future__ import annotations

import threading


class CacheMissError(RuntimeError):
    """A replayed LLM call missed the cache and would have hit the provider."""


class Tripwire:
    """Installed patch state + attempt counter (attempts MUST stay 0)."""

    def __init__(self) -> None:
        self.attempts = 0
        self._lock = threading.Lock()
        self._originals: list[tuple[object, str, object]] = []

    def _record_attempt(self, kind: str, kwargs: dict) -> None:
        with self._lock:
            self.attempts += 1
        model = kwargs.get("model", "?")
        msgs = kwargs.get("messages") or kwargs.get("input") or ""
        digest = str(msgs)[:300]
        msg = (
            f"replay would have called the provider ({kind}, model={model}) — "
            f"cache miss. Restate the ORIGINAL build's extraction/report knobs "
            f"(config drift changes prompts byte-for-byte). Request head: {digest!r}"
        )
        raise CacheMissError(msg)

    def install(self, *, strict_embeddings: bool = False) -> Tripwire:
        import litellm

        def _completion(*_a, **kw):
            self._record_attempt("completion", kw)

        async def _acompletion(*_a, **kw):  # noqa: RUF029 — must be a coroutine fn
            self._record_attempt("acompletion", kw)

        for name, repl in (("completion", _completion), ("acompletion", _acompletion)):
            self._originals.append((litellm, name, getattr(litellm, name)))
            setattr(litellm, name, repl)

        if strict_embeddings:

            def _embedding(*_a, **kw):
                self._record_attempt("embedding", kw)

            async def _aembedding(*_a, **kw):  # noqa: RUF029 — must be a coroutine fn
                self._record_attempt("aembedding", kw)

            for name, repl in (("embedding", _embedding), ("aembedding", _aembedding)):
                self._originals.append((litellm, name, getattr(litellm, name)))
                setattr(litellm, name, repl)
        return self

    def uninstall(self) -> None:
        for obj, name, orig in reversed(self._originals):
            setattr(obj, name, orig)
        self._originals.clear()


def disable_retries(config) -> int:
    """Kill retry/rate-limit wrapping on every model so a miss hits the
    tripwire once, immediately, instead of retrying it N times.

    GraphRagConfig holds graphrag-llm ModelConfig objects in
    completion_models / embedding_models (graph_rag_config.py:61/:66) — there
    is no .models dict. Returns how many model configs were neutered so the
    caller can assert the disable actually bit."""
    n = 0
    for attr in ("completion_models", "embedding_models"):
        for mc in getattr(config, attr, {}).values():
            mc.retry = None
            mc.rate_limit = None
            n += 1
    return n
